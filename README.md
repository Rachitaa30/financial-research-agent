![Financial Research Agent Banner](assets/banner.jpg)

# Financial Research Agent (RAG + SQL + Calculator + Eval)

An upgraded RAG system built as a **tool-calling agent** that answers questions over company annual reports (Form 10-K excerpts) and structured financial statements:

- **`rag_search`** (`src/rag_retriever.py`): Hybrid **BM25 + TF-IDF cosine** retrieval fused with **Reciprocal Rank Fusion (RRF)**, company metadata filtering, section-heading weighting, and lightweight financial term normalization (`R&D` ↔ `Research & Development`, compound hyphenated ratios, plural stemming).
- **`sql_query`** (`src/sql_tool.py`): Strictly **read-only SQLite** execution (`SELECT`/`WITH` only, blocks DDL/DML and stacked statements, opens DB in `mode=ro`).
- **`calculate`** (`src/calculator_tool.py`): Safe **AST-based math & financial ratio evaluator** (never uses Python `eval()`).
- **`agent`** (`src/agent.py`): Clean tool-calling loop supporting both:
  - `mode="local"` (default, **zero API keys required**): deterministic intent & entity tool-calling planner using all three real tools.
  - `mode="llm"`: native OpenAI-compatible function calling when `OPENAI_API_KEY` is set.
- **`evaluate`** (`src/evaluate.py`): 24-question curated benchmark (`data/eval_questions.json`) spanning `sql`, `calculator`, `sql+calculator`, `rag`, and `hybrid` multi-tool questions — reporting **accuracy, tool-selection accuracy, numeric precision, latency (mean/p50/p95), token usage, and estimated USD cost**.

---

## Verified Benchmark Results (`results/eval_summary.md`)

| Metric | Value |
|---|---|
| Questions Evaluated | `24` |
| End-to-End Answer Accuracy | **100.0%** |
| Tool Selection Accuracy | **100.0%** |
| Numeric Precision Accuracy | **100.0%** |
| Latency (mean / p50 / p95) | `0.299 ms` / `0.262 ms` / `0.497 ms` |
| Tokens (input / output) | `12,774` / `1,585` |
| API-Equivalent Cost (GPT-4o-mini rates) | `$0.002867` total (**`$0.119 / 1,000 queries`**) |

### Breakdown by Category

| Category | Count | Answer Accuracy | Tool Accuracy | Mean Latency (ms) |
|---|---:|---:|---:|---:|
| `calculator` | 1 | 100.0% | 100.0% | 0.240 |
| `hybrid` | 2 | 100.0% | 100.0% | 0.496 |
| `rag` | 6 | 100.0% | 100.0% | 0.165 |
| `sql` | 6 | 100.0% | 100.0% | 0.425 |
| `sql+calculator` | 9 | 100.0% | 100.0% | 0.268 |

### Saved Visualizations

![Evaluation Accuracy & Latency by Category](results/eval_breakdown.png)
![Per-Question Latency & Cost Overview](results/latency_cost_overview.png)

---

## Run & Test

```bash
cd 01-financial-research-agent
python data/seed_db.py        # Build SQLite database (MRDP, ARCS, HLGE FY2022–FY2024)
python run_demo.py            # Run interactive batch demo
python -m src.evaluate        # Run full 24-question eval & write results/
pytest -v                     # Run unit & integration tests
```

To run with a real OpenAI-compatible LLM:

```bash
export OPENAI_API_KEY="sk-..."
python run_demo.py --mode llm --question "Compare Aurora Cloud and Helios Grid's FY2024 margins and risks."
```

---

## Author & License

Built by **[Rachita Yadav](https://github.com/Rachitaa30)** · Released under the [MIT License](LICENSE).
