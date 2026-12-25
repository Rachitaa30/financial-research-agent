"""Unit and integration tests for the Financial Research Agent."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.seed_db import seed_database
from src.agent import FinancialResearchAgent
from src.calculator_tool import FinancialCalculator
from src.evaluate import evaluate_agent
from src.rag_retriever import HybridRAGRetriever
from src.sql_tool import SafeSQLTool


@pytest.fixture(scope="module")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("db") / "test_financials.db"
    return seed_database(path)


def test_calculator_safe_eval() -> None:
    calc = FinancialCalculator()
    assert calc.calculate("(18725 / 32850) * 100")["value"] == pytest.approx(57.0015, abs=1e-3)
    with pytest.raises(ValueError):
        calc.calculate("__import__('os').system('echo hi')")
    with pytest.raises(ZeroDivisionError):
        calc.calculate("10 / 0")


def test_sql_tool_blocks_writes(db_path: Path) -> None:
    sql = SafeSQLTool(db_path)
    res = sql.query("SELECT revenue FROM annual_financials WHERE ticker = 'MRDP' AND fiscal_year = 2024")
    assert res["rows"][0]["revenue"] == 32850.0
    with pytest.raises(ValueError):
        sql.query("DROP TABLE companies")
    with pytest.raises(ValueError):
        sql.query("SELECT 1; DELETE FROM companies")


def test_rag_retriever_returns_relevant_chunk() -> None:
    retriever = HybridRAGRetriever(ROOT / "data" / "annual_reports")
    hits = retriever.retrieve("interchange fee regulatory risk", ticker="MRDP", top_k=2)
    assert len(hits) == 2
    assert hits[0]["ticker"] == "MRDP"
    assert "interchange" in hits[0]["text"].lower()


def test_agent_hybrid_query(db_path: Path) -> None:
    agent = FinancialResearchAgent(ROOT / "data" / "annual_reports", db_path)
    resp = agent.answer(
        "What is Helios Grid's net debt to EBITDA ratio in 2024 and how does it compare to its target?"
    )
    assert {"sql_query", "calculate", "rag_search"}.issubset(set(resp.tools_used))
    assert resp.numeric_answer == pytest.approx(3.9205, abs=0.05)


def test_eval_benchmark_passes(db_path: Path) -> None:
    summary = evaluate_agent(db_path=db_path, save_outputs=False)
    assert summary["num_questions"] == 24
    assert summary["answer_accuracy"] >= 0.90
    assert summary["tool_selection_accuracy"] >= 0.95
