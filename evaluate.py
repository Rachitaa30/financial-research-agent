"""Evaluation harness measuring accuracy, tool-selection accuracy, latency, and cost."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.seed_db import DB_PATH, seed_database
from src.agent import (
    DEFAULT_INPUT_PRICE_PER_1M,
    DEFAULT_OUTPUT_PRICE_PER_1M,
    FinancialResearchAgent,
)


def evaluate_agent(
    mode: str = "local",
    eval_path: Path | None = None,
    docs_dir: Path | None = None,
    db_path: Path | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    eval_path = eval_path or (ROOT / "data" / "eval_questions.json")
    docs_dir = docs_dir or (ROOT / "data" / "annual_reports")
    db_path = db_path or DB_PATH
    if not db_path.exists():
        seed_database(db_path)

    questions = json.loads(eval_path.read_text(encoding="utf-8"))
    agent = FinancialResearchAgent(docs_dir=docs_dir, db_path=db_path, mode=mode)

    rows: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = {}

    for item in questions:
        resp = agent.answer(item["question"])

        # Tool selection accuracy: all expected tools must be invoked
        expected_tools = set(item["expected_tools"])
        used_tools = set(resp.tools_used)
        tool_ok = expected_tools.issubset(used_tools)

        # Numeric accuracy
        exp_num = item.get("expected_numeric")
        if exp_num is not None:
            num_ok = (
                resp.numeric_answer is not None
                and abs(resp.numeric_answer - exp_num) <= float(item.get("tolerance", 0.05))
            )
        else:
            num_ok = True

        # Keyword grounding check
        ans_lower = resp.answer.lower()
        kw_hits = sum(1 for kw in item["expected_keywords"] if kw.lower() in ans_lower)
        kw_ok = kw_hits == len(item["expected_keywords"])

        correct = num_ok and kw_ok
        llm_equiv_cost = (
            (resp.input_tokens / 1_000_000.0) * DEFAULT_INPUT_PRICE_PER_1M
            + (resp.output_tokens / 1_000_000.0) * DEFAULT_OUTPUT_PRICE_PER_1M
        )

        record = {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected_tools": item["expected_tools"],
            "tools_used": resp.tools_used,
            "tool_ok": tool_ok,
            "expected_numeric": exp_num,
            "predicted_numeric": resp.numeric_answer,
            "numeric_ok": num_ok,
            "keywords_matched": f"{kw_hits}/{len(item['expected_keywords'])}",
            "correct": correct,
            "latency_ms": resp.latency_ms,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "local_cost_usd": resp.estimated_cost_usd,
            "api_equiv_cost_usd": round(llm_equiv_cost, 6),
        }
        rows.append(record)
        by_category.setdefault(item["category"], []).append(record)

    n = len(rows)
    latencies = [r["latency_ms"] for r in rows]
    summary = {
        "mode": mode,
        "num_questions": n,
        "answer_accuracy": round(sum(r["correct"] for r in rows) / n, 4),
        "tool_selection_accuracy": round(sum(r["tool_ok"] for r in rows) / n, 4),
        "numeric_accuracy": round(
            sum(r["numeric_ok"] for r in rows if r["expected_numeric"] is not None)
            / max(1, sum(1 for r in rows if r["expected_numeric"] is not None)),
            4,
        ),
        "latency_mean_ms": round(statistics.mean(latencies), 3),
        "latency_p50_ms": round(statistics.median(latencies), 3),
        "latency_p95_ms": round(sorted(latencies)[int(0.95 * (n - 1))], 3),
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "total_local_cost_usd": round(sum(r["local_cost_usd"] for r in rows), 8),
        "total_api_equiv_cost_usd": round(sum(r["api_equiv_cost_usd"] for r in rows), 6),
        "avg_api_equiv_cost_per_1k_queries_usd": round(
            (sum(r["api_equiv_cost_usd"] for r in rows) / n) * 1000.0, 4
        ),
        "by_category": {
            cat: {
                "count": len(items),
                "accuracy": round(sum(x["correct"] for x in items) / len(items), 4),
                "tool_accuracy": round(sum(x["tool_ok"] for x in items) / len(items), 4),
                "mean_latency_ms": round(statistics.mean(x["latency_ms"] for x in items), 3),
            }
            for cat, items in sorted(by_category.items())
        },
        "details": rows,
    }

    if save_outputs:
        results_dir = ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "eval_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (results_dir / "eval_summary.md").write_text(_render_markdown(summary), encoding="utf-8")

    return summary


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Financial Research Agent — Evaluation Report",
        "",
        f"- **Mode**: `{summary['mode']}`",
        f"- **Questions Evaluated**: {summary['num_questions']}",
        f"- **End-to-End Answer Accuracy**: **{summary['answer_accuracy']*100:.1f}%**",
        f"- **Tool Selection Accuracy**: **{summary['tool_selection_accuracy']*100:.1f}%**",
        f"- **Numeric Precision Accuracy**: **{summary['numeric_accuracy']*100:.1f}%**",
        f"- **Latency (mean / p50 / p95)**: `{summary['latency_mean_ms']} ms` / `{summary['latency_p50_ms']} ms` / `{summary['latency_p95_ms']} ms`",
        f"- **Tokens (in / out)**: {summary['total_input_tokens']:,} / {summary['total_output_tokens']:,}",
        f"- **API-Equivalent Cost (GPT-4o-mini rates)**: ${summary['total_api_equiv_cost_usd']:.6f} total (**${summary['avg_api_equiv_cost_per_1k_queries_usd']:.3f} / 1,000 queries**)",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Count | Answer Accuracy | Tool Accuracy | Mean Latency (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for cat, stats in summary["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['accuracy']*100:.1f}% | {stats['tool_accuracy']*100:.1f}% | {stats['mean_latency_ms']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Per-Question Results",
            "",
            "| ID | Category | Tools Used | Tool OK | Correct | Latency (ms) |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for r in summary["details"]:
        lines.append(
            f"| `{r['id']}` | `{r['category']}` | {', '.join(r['tools_used'])} | {'PASS' if r['tool_ok'] else 'FAIL'} | {'PASS' if r['correct'] else 'FAIL'} | {r['latency_ms']:.3f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    report = evaluate_agent()
    print(_render_markdown(report))
