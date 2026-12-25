"""Interactive & batch CLI demo for the Financial Research Agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from data.seed_db import DB_PATH, seed_database
from src.agent import FinancialResearchAgent


DEMO_QUESTIONS = [
    "What was Meridian Payments' gross margin in 2024?",
    "What are Meridian Payments' main risk factors regarding interchange fees?",
    "What is Helios Grid's net debt to EBITDA ratio in 2024 and how does it compare to its target?",
    "Which company had the highest operating margin in 2024?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Financial Research Agent demo.")
    parser.add_argument("--mode", choices=["local", "llm"], default="local")
    parser.add_argument("--question", type=str, default=None, help="Single question to ask.")
    args = parser.parse_args()

    if not DB_PATH.exists():
        seed_database(DB_PATH)

    agent = FinancialResearchAgent(
        docs_dir=Path(__file__).resolve().parent / "data" / "annual_reports",
        db_path=DB_PATH,
        mode=args.mode,
    )

    questions = [args.question] if args.question else DEMO_QUESTIONS
    for q in questions:
        resp = agent.answer(q)
        print("=" * 72)
        print(f"Q: {resp.question}")
        print(f"Tools: {', '.join(resp.tools_used)} | Latency: {resp.latency_ms:.2f} ms | Cost (local): ${resp.estimated_cost_usd:.8f}")
        print(f"A: {resp.answer}")
        if resp.citations:
            print(f"Citations: {', '.join(resp.citations)}")


if __name__ == "__main__":
    main()
