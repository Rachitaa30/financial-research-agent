# Financial Research Agent — Evaluation Report

- **Mode**: `local`
- **Questions Evaluated**: 24
- **End-to-End Answer Accuracy**: **100.0%**
- **Tool Selection Accuracy**: **100.0%**
- **Numeric Precision Accuracy**: **100.0%**
- **Latency (mean / p50 / p95)**: `0.299 ms` / `0.262 ms` / `0.497 ms`
- **Tokens (in / out)**: 12,774 / 1,585
- **API-Equivalent Cost (GPT-4o-mini rates)**: $0.002867 total (**$0.119 / 1,000 queries**)

## Breakdown by Category

| Category | Count | Answer Accuracy | Tool Accuracy | Mean Latency (ms) |
|---|---:|---:|---:|---:|
| `calculator` | 1 | 100.0% | 100.0% | 0.240 |
| `hybrid` | 2 | 100.0% | 100.0% | 0.496 |
| `rag` | 6 | 100.0% | 100.0% | 0.165 |
| `sql` | 6 | 100.0% | 100.0% | 0.425 |
| `sql+calculator` | 9 | 100.0% | 100.0% | 0.268 |

## Per-Question Results

| ID | Category | Tools Used | Tool OK | Correct | Latency (ms) |
|---|---|---|---|---|---:|
| `sql_01` | `sql` | sql_query | PASS | PASS | 0.923 |
| `sql_02` | `sql` | sql_query | PASS | PASS | 0.336 |
| `sql_03` | `sql` | sql_query | PASS | PASS | 0.263 |
| `sql_04` | `sql` | sql_query | PASS | PASS | 0.554 |
| `sql_05` | `sql` | sql_query | PASS | PASS | 0.261 |
| `sql_06` | `sql` | sql_query | PASS | PASS | 0.210 |
| `calc_01` | `calculator` | calculate | PASS | PASS | 0.240 |
| `calc_02` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.273 |
| `calc_03` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.342 |
| `calc_04` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.291 |
| `calc_05` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.250 |
| `calc_06` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.238 |
| `calc_07` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.216 |
| `calc_08` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.265 |
| `calc_09` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.285 |
| `calc_10` | `sql+calculator` | sql_query, calculate | PASS | PASS | 0.249 |
| `rag_01` | `rag` | rag_search | PASS | PASS | 0.303 |
| `rag_02` | `rag` | rag_search | PASS | PASS | 0.214 |
| `rag_03` | `rag` | rag_search | PASS | PASS | 0.111 |
| `rag_04` | `rag` | rag_search | PASS | PASS | 0.123 |
| `rag_05` | `rag` | rag_search | PASS | PASS | 0.113 |
| `rag_06` | `rag` | rag_search | PASS | PASS | 0.126 |
| `hybrid_01` | `hybrid` | sql_query, rag_search, calculate | PASS | PASS | 0.495 |
| `hybrid_02` | `hybrid` | sql_query, rag_search, calculate | PASS | PASS | 0.497 |
