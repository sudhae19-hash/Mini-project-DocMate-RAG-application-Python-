# DocMate — Implementation Plan

**Goal:** A Retrieval-Augmented Generation (RAG) web app where students upload course PDFs and ask questions. The app answers strictly from the uploaded PDFs and cites the file name and page number for each fact.

**Fixed Technical Choices:**
- **Python:** 3.13 in `.venv/`
- **PDF Parsing:** PyMuPDF (`import pymupdf`) page by page
- **Chunking:** Custom function (~800 chars per chunk, 120 chars overlap, sentence-boundary aware)
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5`)
- **Vector Store:** FAISS (`faiss-cpu`) `IndexFlatIP` with L2-normalised vectors, persisted in `index/`
- **Keyword Search:** `rank-bm25` (`BM25Okapi`)
- **Hybrid Search:** Reciprocal Rank Fusion (`k = 60`) combining FAISS and BM25
- **LLM:** Ollama (`ollama`, `llama3.2:3b`) or Groq (`groq`, `llama-3.1-8b-instant`), selected via `LLM_PROVIDER` in `.env`
- **UI & Tooling:** Streamlit, `pytest`, `python-dotenv` (no LangChain or LlamaIndex)

---

## Project Structure & File Responsibilities

| Path | Job | Main Functions / Contents |
| :--- | :--- | :--- |
| `.gitignore` | Exclude environment, secrets, and generated artifacts from Git | Ignores `.venv/`, `.env`, `index/`, `__pycache__/`, `.pytest_cache/` |
| `.env.example` | Template for environment configuration | `LLM_PROVIDER`, `GROQ_API_KEY`, `OLLAMA_HOST`, etc. |
| `requirements.txt` | Pin Python dependencies | `pymupdf`, `fastembed`, `faiss-cpu`, `rank-bm25`, `ollama`, `groq`, `streamlit`, `python-dotenv`, `pytest`, `numpy` |
| `rag/__init__.py` | Marks `rag/` as a Python package | Package exports / metadata |
| `rag/config.py` | Centralised settings loaded from `.env` | `get_settings()` / constants for paths (`docs/`, `index/`), chunk size (`800`), overlap (`120`), RRF `k=60`, embedding model, and LLM provider settings |
| `rag/ingest.py` | PDF text extraction and custom chunking | `extract_pdf_pages(pdf_path)`, `chunk_text(text, chunk_size=800, overlap=120)`, `ingest_pdfs(docs_dir)` |
| `rag/indexer.py` | Build, save, and load FAISS + BM25 indices | `embed_texts(texts)`, `build_index(chunks, index_dir)`, `load_index(index_dir)` |
| `rag/retriever.py` | Hybrid search with Reciprocal Rank Fusion | `search_faiss(query, index, top_k)`, `search_bm25(query, bm25, chunks, top_k)`, `reciprocal_rank_fusion(faiss_results, bm25_results, k=60)`, `retrieve(query, index_data, top_k)` |
| `rag/generator.py` | Prompt construction and LLM invocation | `build_prompt(query, retrieved_chunks)`, `generate_answer(query, retrieved_chunks)` (routes to Ollama or Groq) |
| `app.py` | Streamlit web interface | PDF upload & indexing trigger, chat/question input, answer display with `[filename, p. N]` citations |
| `tests/` | Unit and integration tests (`pytest`) | `test_ingest.py`, `test_indexer.py`, `test_retriever.py`, `test_generator.py` |
| `eval/` | Evaluation scripts / test cases | Sample Q&A evaluation script to check citation accuracy and grounding |
| `README.md` | Setup and usage documentation | `.venv` creation (Python 3.13), dependency install, `.env` setup, running Streamlit & `pytest` |

---

## Step-by-Step Build Order (One File per Step)

1. **`.gitignore`** — Set up Git ignore rules first so `.venv/`, `.env`, and `index/` are never tracked.
2. **`.env.example`** — Define the required environment variables (`LLM_PROVIDER`, `GROQ_API_KEY`, etc.).
3. **`requirements.txt`** — List all required Python packages.
4. **`rag/__init__.py`** — Initialize the `rag` package.
5. **`rag/config.py`** — Load `.env` with `python-dotenv` and expose all configuration constants.
6. **`rag/ingest.py`** — Implement PyMuPDF page-by-page extraction and the custom 800-char / 120-overlap sentence-aware chunker.
7. **`rag/indexer.py`** — Implement FastEmbed (`BAAI/bge-small-en-v1.5`), L2 normalisation, FAISS `IndexFlatIP`, BM25Okapi, and disk persistence in `index/`.
8. **`rag/retriever.py`** — Implement FAISS search, BM25 search, and Reciprocal Rank Fusion (`k = 60`).
9. **`rag/generator.py`** — Implement strict grounding prompt and Ollama / Groq switching via `LLM_PROVIDER`.
10. **`app.py`** — Build the Streamlit UI for uploading PDFs to `docs/`, indexing, and asking questions with source citations.
11. **`tests/`** — Add `pytest` tests for ingestion, indexing, retrieval, and generation.
12. **`eval/`** — Add evaluation script/dataset for verifying grounded answers and citations.
13. **`README.md`** — Document setup, `.venv` activation, and running the app and tests.
