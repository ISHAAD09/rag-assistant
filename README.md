# Multi-Source Agentic RAG Assistant
![Tests](https://github.com/ISHAAD09/rag-assistant/actions/workflows/tests.yml/badge.svg)
![Chat](docs/chat.png)
![LangSmith trace](docs/trace.png)

An agentic chatbot built with LangGraph. The LLM (GPT-OSS 120B on Groq) decides on its own which tool to call: hybrid document retrieval, Wikipedia, web search, stock prices or a calculator. Users can upload their own PDFs and ask questions about them, with the supporting passages shown under each answer. Conversations persist in SQLite.

## Architecture

```
User -> Streamlit UI -> LangGraph agent (GPT-OSS 120B via Groq)
                          |-- search_documents -> (Wikipedia corpus + uploaded PDFs) -> ChromaDB dense + BM25 -> RRF fusion -> cross-encoder rerankcross-encoder rerank
                          |-- wikipedia_lookup
                          |-- current_events_search (Tavily)
                          |-- get_stock_price (yfinance)
                          `-- calculate (safe AST evaluator)
SQLite checkpointer: conversation memory per thread_id
LangSmith: tracing of every run
RAGAS: offline evaluation of the retrieval pipelines
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env            # then add your API keys
```

Required keys: `GROQ_API_KEY`. Optional: `TAVILY_API_KEY` (web search), `LANGSMITH_API_KEY` (tracing).

## Usage

```bash
# 1. Download the corpus and build the index (run from the project root, PYTHONPATH=src)
python scripts/download_corpus.py
python scripts/build_index.py

# 2. Chat in the terminal or in the browser
python scripts/chat.py --thread demo
streamlit run app/streamlit_app.py
```

On Windows PowerShell, prefix commands with `$env:PYTHONPATH="src";`.

## Uploading your own documents

In the Streamlit sidebar, use **Upload a PDF**. The text is extracted, chunked and indexed in a separate collection (`data/uploads`), so the evaluation corpus is never modified. The document is searchable immediately and persists across restarts. Answers show the source passages in an expandable box.

Limits: PDFs with extractable text only (no scanned images), 10 MB maximum, and a file name that already exists is rejected.

## Tests

```bash
pytest -v
```

All unit tests use fakes for the LLM, web, stock and embedding services, so they run offline.

## Evaluation

Golden dataset: 26 question-answer pairs, each with an evidence sentence verified to exist in the source documents.

Retrieval hit rate (evidence chunk in top-k):

| Pipeline | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|
| Dense | 0.81 | 0.85 | 0.92 |
| BM25 | 0.85 | 0.88 | 0.96 |
| Hybrid (RRF) | 0.85 | 0.92 | 0.92 |
| Hybrid + rerank | 0.85 | 0.92 | 0.92 |

RAGAS (judge: GPT-OSS 120B on Groq, top-5 contexts):

| Pipeline | Context Precision | Context Recall |
|---|---|---|
| dense | 0.896 | 1.000 |
| hybrid | 0.907 | 1.000 |
| hybrid+rerank | 0.945 | 1.000 |

Latency (10 traced end-to-end agent runs, including retrieval, reranking, tool calls and two LLM calls): P50 2.48s, mean 2.91s, max 7.71s. Document questions take about 2.4 to 3.3s; the slowest run was a live stock-price lookup (7.71s).

## Known limitations

- The corpus is four Wikipedia articles, so the evaluation set is small and differences of one question are within noise.
- Reranking changed per-question precision for 12 of 26 questions (7 better, 5 worse), so its average gain is not statistically meaningful at this size.
- GPT-OSS can confuse a tool named `web_search` with its built-in browsing tool, so the tool is named `current_events_search`.
- Uploaded documents live in one shared store, so this is a single-user app; there is no per-user separation.
- Evaluation numbers cover the Wikipedia corpus only; uploaded documents are not part of the golden set.