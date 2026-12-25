
"""Tool-calling Financial Research Agent.

Supports:
  1. `rag_search`: Hybrid BM25 + TF-IDF retrieval over annual report text
  2. `sql_query`: Safe read-only SQLite queries over financial statements
  3. `calculate`: Safe AST-based financial ratio & arithmetic calculator

Runs in `local` mode (deterministic tool-calling planner, zero API keys) or
`llm` mode (native function-calling loop with Gemini or OpenAI-compatible APIs).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .calculator_tool import FinancialCalculator
from .rag_retriever import HybridRAGRetriever
from .sql_tool import SafeSQLTool


# Standard pricing assumptions (USD per 1M tokens).
# These are approximate OpenAI-style assumptions, not Gemini billing prices.
DEFAULT_INPUT_PRICE_PER_1M = 0.15
DEFAULT_OUTPUT_PRICE_PER_1M = 0.60
LOCAL_ENERGY_PRICE_PER_1M = 0.0005

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "Retrieve relevant narrative passages from company FY2024 annual reports (risks, strategy, governance, business overview).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query text."
                    },
                    "ticker": {
                        "type": "string",
                        "description": "Optional ticker filter (MRDP, ARCS, HLGE)."
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of passages to return.",
                        "default": 3
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Execute a read-only SELECT query against the SQLite financial database (tables: companies, annual_financials, segment_revenue).",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Read-only SQL SELECT statement."
                    },
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Safely evaluate an arithmetic expression for financial ratios, margins, growth rates, or comparisons.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression, e.g. (18725 / 32850) * 100"
                    },
                },
                "required": ["expression"],
            },
        },
    },
]

COMPANY_ALIASES: dict[str, str] = {
    "meridian": "MRDP",
    "mrdp": "MRDP",
    "meridian payments": "MRDP",
    "aurora": "ARCS",
    "arcs": "ARCS",
    "aurora cloud": "ARCS",
    "helios": "HLGE",
    "hlge": "HLGE",
    "helios grid": "HLGE",
}


def estimate_tokens(text: str) -> int:
    """Rough subword token approximation (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


@dataclass
class ToolCallTrace:
    tool: str
    arguments: dict[str, Any]
    result: Any
    latency_ms: float


@dataclass
class AgentResponse:
    question: str
    answer: str
    numeric_answer: float | None
    mode: str
    tools_used: list[str]
    citations: list[str]
    tool_trace: list[ToolCallTrace] = field(default_factory=list)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_ticker(question: str) -> str | None:
    q = question.lower()
    for alias in sorted(COMPANY_ALIASES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", q):
            return COMPANY_ALIASES[alias]
    return None


def _detect_years(question: str) -> list[int]:
    years = sorted({int(y) for y in re.findall(r"\b(202[234])\b", question)})
    return years


class FinancialResearchAgent:
    """Multi-tool agent combining RAG text retrieval, SQLite financial queries, and safe math."""

    def __init__(
        self,
        docs_dir: Path | str,
        db_path: Path | str,
        mode: str = "local",
        model: str = "gemini-3.8-flash",
    ) -> None:
        self.retriever = HybridRAGRetriever(docs_dir)
        self.sql_tool = SafeSQLTool(db_path)
        self.calculator = FinancialCalculator()
        self.mode = mode
        self.model = model

    def _call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        trace: list[ToolCallTrace],
    ) -> Any:
        t0 = time.perf_counter()

        if name == "rag_search":
            res = self.retriever.retrieve(
                query=arguments["query"],
                top_k=int(arguments.get("top_k", 3)),
                ticker=arguments.get("ticker"),
            )
        elif name == "sql_query":
            res = self.sql_tool.query(arguments["sql"])
        elif name == "calculate":
            res = self.calculator.calculate(arguments["expression"])
        else:
            raise ValueError(f"Unknown tool: {name}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        trace.append(
            ToolCallTrace(
                tool=name,
                arguments=arguments,
                result=res,
                latency_ms=round(elapsed_ms, 3),
            )
        )

        return res

    def _compute_cost(self, in_tokens: int, out_tokens: int, mode: str) -> float:
        if mode == "local":
            return (
                ((in_tokens + out_tokens) / 1_000_000.0)
                * LOCAL_ENERGY_PRICE_PER_1M
            )

        return (
            (in_tokens / 1_000_000.0) * DEFAULT_INPUT_PRICE_PER_1M
            + (out_tokens / 1_000_000.0) * DEFAULT_OUTPUT_PRICE_PER_1M
        )

    def answer(self, question: str) -> AgentResponse:
        t_start = time.perf_counter()

        if self.mode == "llm" and (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        ):
            resp = self._answer_with_llm(question)
        else:
            resp = self._answer_local(question)

        resp.latency_ms = round(
            (time.perf_counter() - t_start) * 1000.0,
            3,
        )

        return resp

    def _answer_with_llm(self, question: str) -> AgentResponse:
        """Execute function calling using Gemini or OpenAI."""

        from openai import OpenAI

        gemini_key = os.environ.get("GEMINI_API_KEY")

        if gemini_key:
            # Gemini API through Google's OpenAI-compatible endpoint.
            client = OpenAI(
                api_key=gemini_key,
                base_url=(
                    "https://generativelanguage.googleapis.com/v1beta/openai/"
                ),
            )
        else:
            # Standard OpenAI-compatible endpoint.
            client = OpenAI(
                api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OPENAI_BASE_URL") or None,
            )

        schema = self.sql_tool.get_schema()

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
    "You are an expert financial research analyst with access "
    "to three tools: rag_search, sql_query, and calculate.\n\n"

    "TOOL SELECTION RULES:\n\n"

    "1. SQL TOOL:\n"
    "Use sql_query whenever the question asks for financial "
    "figures, revenue, profit, expenses, margins, debt, cash, "
    "or other historical financial data.\n"
    "Never invent financial figures. Retrieve them from the database.\n\n"

    "2. CALCULATOR TOOL:\n"
    "Use calculate whenever the question requires arithmetic, "
    "financial ratios, percentages, margins, growth rates, "
    "or comparisons involving calculations.\n"
    "For financial ratios, first retrieve the required values "
    "using SQL, then pass the exact arithmetic expression "
    "to calculate.\n"
    "Do not calculate ratios mentally.\n\n"

    "3. RAG TOOL:\n"
    "Use rag_search for qualitative information from annual reports, "
    "including business overview, risks, strategy, governance, "
    "management commentary, and strategic priorities.\n\n"

    "4. MULTI-TOOL QUESTIONS:\n"
    "When a question requests both financial metrics and qualitative "
    "explanations, you MUST use all relevant tools.\n"
    "For example, if asked to calculate gross margin and explain "
    "business risks:\n"
    "- First call sql_query to retrieve revenue and gross profit.\n"
    "- Then call calculate using (gross_profit / revenue) * 100.\n"
    "- Also call rag_search to retrieve business risks.\n"
    "- Finally combine the actual results into one clear answer.\n\n"

    "5. ACCURACY:\n"
    "Use only retrieved database values and document passages.\n"
    "Preserve USD millions as the financial database unit.\n"
    "Clearly show formulas, inputs, calculated results, and citations.\n"
    "Never claim a tool was used unless it actually executed.\n\n"

    f"Database schema:\n{schema}"
),
            },
            {
                "role": "user",
                "content": question,
            },
        ]

        trace: list[ToolCallTrace] = []
        in_tokens = 0
        out_tokens = 0
        final_text = ""

        for _ in range(5):
            completion = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.0,
            )

            if completion.usage:
                in_tokens += completion.usage.prompt_tokens
                out_tokens += completion.usage.completion_tokens

            msg = completion.choices[0].message

            if not msg.tool_calls:
                final_text = msg.content or ""
                break

            messages.append(msg.model_dump(exclude_none=True))

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")

                result = self._call_tool(
                    tc.function.name,
                    args,
                    trace,
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )

        tools_used = list(dict.fromkeys(t.tool for t in trace))

        cost = self._compute_cost(
            in_tokens,
            out_tokens,
            mode="llm",
        )

        return AgentResponse(
            question=question,
            answer=final_text,
            numeric_answer=self._extract_last_number(final_text),
            mode="llm",
            tools_used=tools_used,
            citations=self._extract_citations(trace),
            tool_trace=trace,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_cost_usd=round(cost, 6),
        )

    @staticmethod
    def _extract_last_number(text: str) -> float | None:
        matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)

        if not matches:
            return None

        return float(matches[-1].replace(",", ""))

    @staticmethod
    def _extract_citations(trace: list[ToolCallTrace]) -> list[str]:
        citations: list[str] = []

        for step in trace:
            if step.tool == "rag_search":
                for chunk in step.result:
                    cite = f"{chunk['source_file']}#{chunk['section']}"

                    if cite not in citations:
                        citations.append(cite)

            elif step.tool == "sql_query":
                cite = "financials.db"

                if cite not in citations:
                    citations.append(cite)

        return citations

    def _answer_local(self, question: str) -> AgentResponse:
        """Deterministic offline tool-calling planner covering SQL, Calculator, RAG, and Hybrid queries."""

        q = question.lower()
        ticker = _detect_ticker(question)
        years = _detect_years(question)
        year = years[-1] if years else 2024

        trace: list[ToolCallTrace] = []
        in_tokens = estimate_tokens(question) + 220

        answer = ""
        numeric_answer: float | None = None

        # 1. Pure direct arithmetic check.
        if ticker is None and re.search(
            r"calculate|compute|what is\s+[\d.(]",
            q,
        ) and not any(
            kw in q
            for kw in (
                "highest", "lowest", "compare", "total",
                "average", "company", "largest", "rank",
            )
        ):
            expr_match = re.search(
                r"[\d().+\-*/^\s]{3,}",
                question,
            )

            if expr_match:
                expr = expr_match.group(0).strip().replace("^", "**")

                calc = self._call_tool(
                    "calculate",
                    {"expression": expr},
                    trace,
                )

                numeric_answer = calc["value"]
                answer = f"Calculated `{expr}` = {numeric_answer:,.4f}."

                return self._finalize(
                    question, answer, numeric_answer, trace, in_tokens
                )

        # 2. Qualitative / annual-report narrative detection.
        qualitative_terms = (
            "risk", "priority", "priorities", "strategy", "strategic",
            "renewable", "net-zero", "co2", "emissions", "buyback",
            "repurchase", "dividend", "supplier", "patent", "interchange",
            "bnpl", "battery", "ppa", "retention", "ndr", "governance",
            "committee", "ceo", "data center", "ai", "fraud", "silicon",
            "sovereign", "interconnection", "tariff", "merchant", "wallet",
            "tpv", "capacity", "gigawatt", "environmental", "target",
            "focus", "focused", "compare", "outlook", "plan", "explain",
            "describe", "commentary", "why", "how does",
        )

        metric_terms = (
            "revenue", "gross profit", "gross margin", "operating income",
            "operating margin", "net income", "net margin", "ebitda",
            "r&d", "capex", "capital expenditure", "operating cash flow",
            "free cash flow", "fcf", "debt", "net debt", "cash", "equity",
            "roe", "return on equity", "eps", "earnings per share",
            "assets", "liabilities", "segment", "growth", "yoy", "margin",
            "shares",
        )

        has_qual = any(t in q for t in qualitative_terms)
        has_metric = any(t in q for t in metric_terms)

        # 3. Hybrid query: financial metrics AND annual-report narrative.
        if ticker and has_qual and has_metric:
            sql_res = self._call_tool(
                "sql_query",
                {
                    "sql": (
                        f"SELECT * FROM annual_financials "
                        f"WHERE ticker = '{ticker}' "
                        f"AND fiscal_year = {year}"
                    )
                },
                trace,
            )

            rag_res = self._call_tool(
                "rag_search",
                {
                    "query": question,
                    "ticker": ticker,
                    "top_k": 2,
                },
                trace,
            )

            parts: list[str] = []

            if sql_res["rows"]:
                row = sql_res["rows"][0]

                if "net debt" in q and "ebitda" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['total_debt']} - "
                                f"{row['cash_and_equiv']}) / "
                                f"{row['ebitda']}"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    parts.append(
                        f"{ticker} FY{year} Net Debt / EBITDA is "
                        f"{numeric_answer:.2f}x "
                        f"(Debt: ${row['total_debt']:,.0f}M, "
                        f"Cash: ${row['cash_and_equiv']:,.0f}M, "
                        f"EBITDA: ${row['ebitda']:,.0f}M)."
                    )

                elif "free cash flow" in q or "fcf" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"{row['operating_cash_flow']} - "
                                f"{row['capex']}"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    parts.append(
                        f"{ticker} FY{year} Free Cash Flow is "
                        f"${numeric_answer:,.1f}M "
                        f"(OCF: ${row['operating_cash_flow']:,.0f}M "
                        f"− CapEx: ${row['capex']:,.0f}M)."
                    )

                elif "r&d" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['r_and_d']} / "
                                f"{row['revenue']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    parts.append(
                        f"{ticker} FY{year} R&D expense was "
                        f"${row['r_and_d']:,.0f}M "
                        f"({numeric_answer:.2f}% of revenue)."
                    )

                else:
                    numeric_answer = row["revenue"]
                    parts.append(
                        f"{ticker} FY{year} revenue was "
                        f"${row['revenue']:,.0f}M."
                    )

            if rag_res:
                snippet = rag_res[0]["text"].replace("\n", " ")

                parts.append(
                    f"From {rag_res[0]['source_file']} "
                    f"({rag_res[0]['section']}): {snippet}"
                )

            answer = " ".join(parts)

            return self._finalize(
                question, answer, numeric_answer, trace, in_tokens
            )

        # 4. Cross-company SQL comparison / ranking queries.
        if ticker is None and has_metric:
            if "highest" in q or "largest" in q or "lowest" in q:
                order = "ASC" if "lowest" in q else "DESC"

                col_map = {
                    "net income": "net_income",
                    "ebitda": "ebitda",
                    "capex": "capex",
                    "debt": "total_debt",
                    "cash": "cash_and_equiv",
                    "r&d": "r_and_d",
                    "revenue": "revenue",
                }

                col = next(
                    (v for k, v in col_map.items() if k in q),
                    "revenue",
                )

                if "operating margin" in q:
                    res = self._call_tool(
                        "sql_query",
                        {
                            "sql": (
                                f"SELECT c.name, f.ticker, "
                                f"f.operating_income, f.revenue "
                                f"FROM annual_financials f "
                                f"JOIN companies c ON f.ticker = c.ticker "
                                f"WHERE f.fiscal_year = {year} "
                                f"ORDER BY "
                                f"(f.operating_income / f.revenue) "
                                f"{order} LIMIT 1"
                            )
                        },
                        trace,
                    )

                    row = res["rows"][0]

                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['operating_income']} / "
                                f"{row['revenue']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    answer = (
                        f"{row['name']} ({row['ticker']}) had the "
                        f"{'lowest' if order == 'ASC' else 'highest'} "
                        f"FY{year} operating margin at "
                        f"{numeric_answer:.2f}%."
                    )

                else:
                    res = self._call_tool(
                        "sql_query",
                        {
                            "sql": (
                                f"SELECT c.name, f.ticker, "
                                f"f.{col} AS value "
                                f"FROM annual_financials f "
                                f"JOIN companies c ON f.ticker = c.ticker "
                                f"WHERE f.fiscal_year = {year} "
                                f"ORDER BY f.{col} {order} LIMIT 1"
                            )
                        },
                        trace,
                    )

                    row = res["rows"][0]
                    numeric_answer = float(row["value"])

                    answer = (
                        f"{row['name']} ({row['ticker']}) had the "
                        f"{'lowest' if order == 'ASC' else 'highest'} "
                        f"FY{year} {col.replace('_', ' ')} at "
                        f"${numeric_answer:,.1f}M."
                    )

                return self._finalize(
                    question, answer, numeric_answer, trace, in_tokens
                )

            if "total" in q or "combined" in q:
                col = "net_income" if "net income" in q else "revenue"

                res = self._call_tool(
                    "sql_query",
                    {
                        "sql": (
                            f"SELECT SUM({col}) AS total_val "
                            f"FROM annual_financials "
                            f"WHERE fiscal_year = {year}"
                        )
                    },
                    trace,
                )

                numeric_answer = float(res["rows"][0]["total_val"])

                answer = (
                    f"Combined FY{year} {col.replace('_', ' ')} "
                    f"across all three companies was "
                    f"${numeric_answer:,.1f}M."
                )

                return self._finalize(
                    question, answer, numeric_answer, trace, in_tokens
                )

        # 5. Single-company SQL + Calculator queries.
        if ticker and has_metric:

            # Segment revenue.
            if "segment" in q:
                res = self._call_tool(
                    "sql_query",
                    {
                        "sql": (
                            f"SELECT segment, revenue FROM segment_revenue "
                            f"WHERE ticker = '{ticker}' "
                            f"AND fiscal_year = {year} "
                            f"ORDER BY revenue DESC"
                        )
                    },
                    trace,
                )

                rows = res["rows"]

                if "largest" in q or "top" in q or "highest" in q:
                    top = rows[0]
                    numeric_answer = float(top["revenue"])

                    answer = (
                        f"{ticker}'s largest FY{year} segment was "
                        f"{top['segment']} with "
                        f"${numeric_answer:,.1f}M in revenue."
                    )

                else:
                    summary = ", ".join(
                        f"{r['segment']}: ${r['revenue']:,.0f}M"
                        for r in rows
                    )

                    numeric_answer = (
                        float(rows[0]["revenue"]) if rows else None
                    )

                    answer = (
                        f"{ticker} FY{year} segment revenue — {summary}."
                    )

                return self._finalize(
                    question, answer, numeric_answer, trace, in_tokens
                )

            # YoY growth.
            if "growth" in q or "yoy" in q or len(years) == 2:
                y_prev, y_curr = (
                    (years[0], years[1])
                    if len(years) == 2
                    else (year - 1, year)
                )

                col = (
                    "net_income"
                    if "net income" in q
                    else ("ebitda" if "ebitda" in q else "revenue")
                )

                res = self._call_tool(
                    "sql_query",
                    {
                        "sql": (
                            f"SELECT fiscal_year, {col} AS val "
                            f"FROM annual_financials "
                            f"WHERE ticker = '{ticker}' "
                            f"AND fiscal_year IN ({y_prev}, {y_curr}) "
                            f"ORDER BY fiscal_year"
                        )
                    },
                    trace,
                )

                by_year = {
                    r["fiscal_year"]: float(r["val"])
                    for r in res["rows"]
                }

                if y_prev in by_year and y_curr in by_year:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"(({by_year[y_curr]} - "
                                f"{by_year[y_prev]}) / "
                                f"{by_year[y_prev]}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    answer = (
                        f"{ticker} {col.replace('_', ' ')} grew "
                        f"{numeric_answer:.2f}% from FY{y_prev} "
                        f"(${by_year[y_prev]:,.0f}M) to FY{y_curr} "
                        f"(${by_year[y_curr]:,.0f}M)."
                    )

                    return self._finalize(
                        question, answer, numeric_answer, trace, in_tokens
                    )

            # Fetch row for ratios and direct lookups.
            res = self._call_tool(
                "sql_query",
                {
                    "sql": (
                        f"SELECT * FROM annual_financials "
                        f"WHERE ticker = '{ticker}' "
                        f"AND fiscal_year = {year}"
                    )
                },
                trace,
            )

            if res["rows"]:
                row = res["rows"][0]

                if "gross margin" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['gross_profit']} / "
                                f"{row['revenue']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    answer = (
                        f"{ticker} FY{year} gross margin was "
                        f"{numeric_answer:.2f}% "
                        f"(${row['gross_profit']:,.0f}M / "
                        f"${row['revenue']:,.0f}M)."
                    )

                elif "operating margin" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['operating_income']} / "
                                f"{row['revenue']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    answer = (
                        f"{ticker} FY{year} operating margin was "
                        f"{numeric_answer:.2f}% "
                        f"(${row['operating_income']:,.0f}M / "
                        f"${row['revenue']:,.0f}M)."
                    )

                elif "net margin" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['net_income']} / "
                                f"{row['revenue']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]

                    answer = (
                        f"{ticker} FY{year} net profit margin was "
                        f"{numeric_answer:.2f}% "
                        f"(${row['net_income']:,.0f}M / "
                        f"${row['revenue']:,.0f}M)."
                    )

                elif (
                    "free cash flow" in q
                    or "fcf margin" in q
                    or "fcf" in q
                ):
                    if "margin" in q:
                        calc = self._call_tool(
                            "calculate",
                            {
                                "expression": (
                                    f"(({row['operating_cash_flow']} - "
                                    f"{row['capex']}) / "
                                    f"{row['revenue']}) * 100"
                                )
                            },
                            trace,
                        )

                        numeric_answer = calc["value"]
                        answer = (
                            f"{ticker} FY{year} FCF margin was "
                            f"{numeric_answer:.2f}%."
                        )

                    else:
                        calc = self._call_tool(
                            "calculate",
                            {
                                "expression": (
                                    f"{row['operating_cash_flow']} - "
                                    f"{row['capex']}"
                                )
                            },
                            trace,
                        )

                        numeric_answer = calc["value"]

                        answer = (
                            f"{ticker} FY{year} Free Cash Flow was "
                            f"${numeric_answer:,.1f}M "
                            f"(${row['operating_cash_flow']:,.0f}M "
                            f"− ${row['capex']:,.0f}M)."
                        )

                elif "debt-to-equity" in q or "debt to equity" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"{row['total_debt']} / "
                                f"{row['stockholders_equity']}"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]
                    answer = (
                        f"{ticker} FY{year} debt-to-equity ratio was "
                        f"{numeric_answer:.2f}x."
                    )

                elif "net debt" in q and "ebitda" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['total_debt']} - "
                                f"{row['cash_and_equiv']}) / "
                                f"{row['ebitda']}"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]
                    answer = (
                        f"{ticker} FY{year} net debt / EBITDA was "
                        f"{numeric_answer:.2f}x."
                    )

                elif "net debt" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"{row['total_debt']} - "
                                f"{row['cash_and_equiv']}"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]
                    answer = (
                        f"{ticker} FY{year} net debt was "
                        f"${numeric_answer:,.1f}M."
                    )

                elif "roe" in q or "return on equity" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['net_income']} / "
                                f"{row['stockholders_equity']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]
                    answer = (
                        f"{ticker} FY{year} Return on Equity (ROE) "
                        f"was {numeric_answer:.2f}%."
                    )

                elif "eps" in q or "earnings per share" in q:
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"{row['net_income']} / "
                                f"{row['shares_out_m']}"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]
                    answer = (
                        f"{ticker} FY{year} EPS was "
                        f"${numeric_answer:.2f} per share."
                    )

                elif (
                    "r&d" in q
                    and (
                        "%" in q
                        or "percent" in q
                        or "percentage" in q
                        or "share" in q
                        or "ratio" in q
                    )
                ):
                    calc = self._call_tool(
                        "calculate",
                        {
                            "expression": (
                                f"({row['r_and_d']} / "
                                f"{row['revenue']}) * 100"
                            )
                        },
                        trace,
                    )

                    numeric_answer = calc["value"]
                    answer = (
                        f"{ticker} FY{year} R&D as a percentage "
                        f"of revenue was {numeric_answer:.2f}%."
                    )

                else:
                    direct_map = {
                        "ebitda": "ebitda",
                        "net income": "net_income",
                        "operating income": "operating_income",
                        "gross profit": "gross_profit",
                        "operating cash flow": "operating_cash_flow",
                        "capex": "capex",
                        "capital expenditure": "capex",
                        "r&d": "r_and_d",
                        "total debt": "total_debt",
                        "debt": "total_debt",
                        "cash": "cash_and_equiv",
                        "equity": "stockholders_equity",
                        "assets": "total_assets",
                        "liabilities": "total_liabilities",
                        "revenue": "revenue",
                    }

                    col = next(
                        (v for k, v in direct_map.items() if k in q),
                        "revenue",
                    )

                    numeric_answer = float(row[col])

                    answer = (
                        f"{ticker} FY{year} {col.replace('_', ' ')} "
                        f"was ${numeric_answer:,.1f}M."
                    )

                return self._finalize(
                    question, answer, numeric_answer, trace, in_tokens
                )

        # 6. Default qualitative RAG lookup.
        rag_res = self._call_tool(
            "rag_search",
            {
                "query": question,
                "ticker": ticker,
                "top_k": 3,
            },
            trace,
        )

        if rag_res:
            top = rag_res[0]

            answer = (
                f"[{top['source_file']} — {top['section']}]\n"
                f"{top['text']}"
            )

            numeric_answer = self._extract_last_number(top["text"])

        else:
            answer = (
                "No relevant annual report passage or structured "
                "financial data found."
            )

        return self._finalize(
            question, answer, numeric_answer, trace, in_tokens
        )

    def _finalize(
        self,
        question: str,
        answer: str,
        numeric_answer: float | None,
        trace: list[ToolCallTrace],
        in_tokens: int,
    ) -> AgentResponse:

        context_str = json.dumps([t.result for t in trace])

        total_in = in_tokens + estimate_tokens(context_str)
        total_out = estimate_tokens(answer)

        tools_used = list(dict.fromkeys(t.tool for t in trace))

        cost = self._compute_cost(
            total_in,
            total_out,
            mode="local",
        )

        return AgentResponse(
            question=question,
            answer=answer,
            numeric_answer=numeric_answer,
            mode="local",
            tools_used=tools_used,
            citations=self._extract_citations(trace),
            tool_trace=trace,
            input_tokens=total_in,
            output_tokens=total_out,
            estimated_cost_usd=round(cost, 8),
        )
