![Financial Research Agent Banner](assets/banner.jpg)

# Financial Research Agent
### RAG + SQL + Calculator + Evaluation

An intelligent financial research agent that answers questions using company annual reports and structured financial statements. It combines hybrid Retrieval-Augmented Generation (RAG), secure SQL querying, and safe financial calculations through a tool-calling architecture.

## Key Features

### 1. Hybrid RAG Search — `src/rag_retriever.py`
- BM25 and TF-IDF cosine similarity retrieval.
- Reciprocal Rank Fusion (RRF) for combining search results.
- Company metadata filtering and section-heading weighting.
- Financial terminology normalization, including R&D and compound financial ratios.
- Source-level citations for retrieved information.

### 2. Secure SQL Querying — `src/sql_tool.py`
- Read-only SQLite execution.
- Supports `SELECT` and `WITH` queries.
- Blocks DDL, DML, and stacked SQL statements.
- Opens the database in read-only mode (`mode=ro`).

### 3. Safe Financial Calculator — `src/calculator_tool.py`
- AST-based mathematical expression evaluation.
- Supports financial ratios, margins, percentages, and arithmetic.
- Does not use Python's unsafe `eval()` function.

### 4. Tool-Calling Agent — `src/agent.py`

Supports two execution modes:

- **Local Mode:** Deterministic intent and entity-based tool planner. Runs without API keys.
- **LLM Mode:** Uses native OpenAI-compatible function calling for intelligent tool selection.

### 5. Evaluation Framework — `src/evaluate.py`
- 24-question curated benchmark.
- Covers SQL, calculator, SQL + calculator, RAG, and hybrid multi-tool queries.
- Evaluates answer accuracy, tool-selection accuracy, and numeric precision.
- Measures latency (mean, p50, p95), token usage, and estimated API cost.

---

## Verified Benchmark Results

Source: `results/eval_summary.md`

| Metric | Result |
|---|---:|
| Questions evaluated | 24 |
| End-to-end answer accuracy | **100.0%** |
| Tool-selection accuracy | **100.0%** |
| Numeric precision accuracy | **100.0%** |
| Mean latency | 0.299 ms |
| Median latency (p50) | 0.262 ms |
| p95 latency | 0.497 ms |
| Input tokens | 12,774 |
| Output tokens | 1,585 |
| Estimated API-equivalent cost | $0.002867 |

<caption>Cost estimate based on GPT-4o-mini pricing assumptions, not necessarily actual API expenditure.</caption>

### Evaluation by Category

| Category | Questions | Answer Accuracy | Tool Accuracy | Mean Latency |
|---|---:|---:|---:|---:|
| Calculator | 1 | 100% | 100% | 0.240 ms |
| Hybrid | 2 | 100% | 100% | 0.496 ms |
| RAG | 6 | 100% | 100% | 0.165 ms |
| SQL | 6 | 100% | 100% | 0.425 ms |
| SQL + Calculator | 9 | 100% | 100% | 0.268 ms |

### Evaluation Visualizations

![Evaluation Accuracy and Latency](results/eval_breakdown.png)

![Per-Question Latency and Cost](results/latency_cost_overview.png)

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Retrieval | BM25, TF-IDF, RRF |
| Database | SQLite |
| Query Processing | Read-only SQL |
| Calculator | Python AST |
| AI Integration | OpenAI-compatible Function Calling |
| Evaluation | Custom Benchmark Framework |
| Testing | Pytest |
| Development Environment | VS Code |

## Project Architecture

```text
                    User Question
                          |
                          v
                Financial Research Agent
                          |
             +------------+------------+
             |            |            |
             v            v            v
         RAG Search    SQL Query   Calculator
             |            |            |
             v            v            v
        Annual Reports  SQLite     AST Evaluator
             |            |            |
             +------------+------------+
                          |
                          v
                  Final Research Answer
                          |
                          v
                    Citations
```

## Project Structure

```text
01-financial-research-agent/
│
├── src/
│   ├── agent.py
│   ├── rag_retriever.py
│   ├── sql_tool.py
│   ├── calculator_tool.py
│   └── evaluate.py
│
├── data/
│   ├── eval_questions.json
│   └── seed_db.py
│
├── results/
│   ├── eval_summary.md
│   ├── eval_breakdown.png
│   └── latency_cost_overview.png
│
├── assets/
│   └── banner.jpg
│
├── run_demo.py
├── requirements.txt
├── LICENSE
└── README.md
```

*The structure above represents the expected layout. Adjust it to match the actual files in your repository.*

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd 01-financial-research-agent
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the environment

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Initialize the financial database

```bash
python data/seed_db.py
```

This builds the SQLite database for the supported companies and fiscal years.

---

## Running the Project

### Local Mode (No API Key Required)

Run the agent without connecting to an external LLM.

```bash
python run_demo.py --mode local --question "What was Aurora Cloud's FY2024 revenue?"
```

Example business research query:

```bash
python run_demo.py --mode local --question "What are Aurora Cloud's major business risks?"
```

### LLM Mode (Google Gemini)

The project supports Google Gemini through its OpenAI-compatible API endpoint.

**Step 1: Get a Gemini API key**

Create an API key using [Google AI Studio](https://aistudio.google.com/apikey).

**Step 2: Set the environment variable**

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

**Step 3: Run the agent**

```powershell
python run_demo.py --mode llm --question "Compare Aurora Cloud and Helios Grid's FY2024 margins and risks."
```

### LLM Mode (OpenAI)

Alternatively, configure an OpenAI API key:

```powershell
$env:OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```

Then run:

```powershell
python run_demo.py --mode llm --question "Compare Aurora Cloud and Helios Grid's FY2024 margins and risks."
```

**Note:** LLM mode requires a valid API key, an available model, and sufficient API quota or credits. The Gemini and OpenAI configurations depend on the corresponding provider settings in `src/agent.py`.

Never commit API keys or secrets to GitHub.

---

## Evaluation and Testing

### Run the complete evaluation benchmark

```bash
python -m src.evaluate
```

This evaluates the agent using the curated 24-question benchmark and generates evaluation results.

### Run unit and integration tests

```bash
pytest -v
```

### Example Research Questions

**Business Research**
```text
What are Aurora Cloud's major business risks?
```

**Financial Data Retrieval**
```text
What was Aurora Cloud's total revenue in FY2024?
```

**Financial Calculations**
```text
Calculate Aurora Cloud's FY2024 gross margin.
```

**Multi-Tool Research**
```text
Compare Aurora Cloud and Helios Grid's FY2024 margins and risks.
```

---

## Security and Reliability

- SQL execution is restricted to read-only queries.
- Mathematical expressions are evaluated using a safe AST-based calculator.
- Retrieved annual-report information includes source citations.
- API credentials are configured through environment variables.
- Local execution is available without external API credentials.

## Future Improvements

- Improve multi-tool orchestration for complex financial research.
- Expand the benchmark with additional companies and fiscal years.
- Build an interactive financial research dashboard.
- Add automated financial comparisons and visualizations.
- Integrate more annual reports and financial datasets.

---

## Author

**[Rachita Yadav](https://github.com/Rachitaa30)**

Final-Year Electronics and Communication Engineering Student

[GitHub](https://github.com/Rachitaa30) · [LinkedIn](https://linkedin.com/in/rachita-yadav-066aa831b)

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
