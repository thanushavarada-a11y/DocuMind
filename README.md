# DocuMind

DocuMind is a production-style Retrieval-Augmented Generation (RAG) web application for querying PDF documents with grounded citations (source file name and page number). It uses FastAPI for the backend API, a lightweight custom SQLite + NumPy vector store (`app/vector_store.py`), the Google Gemini API for both embeddings and answer generation (avoiding heavy local ML models, PyTorch, and gRPC native dependencies), Streamlit for the user interface, and pytest for automated testing.

## Setup

1. **Create and activate a Python 3.13 virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3.13 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Google Gemini API key:

   On Windows (PowerShell):
   ```powershell
   Copy-Item .env.example .env
   ```

   On macOS / Linux:
   ```bash
   cp .env.example .env
   ```

   Then open `.env` and replace `your_gemini_api_key_here` with your actual key.

## How ingestion works

The ingestion pipeline (`app/ingestion.py` + `scripts/ingest.py`) prepares PDFs for future retrieval in five steps:

1. **Extract text page by page** — `pypdf` reads each PDF while keeping 1-based page numbers and the source file name for citations. Empty pages are skipped, and PDFs with no extractable text (such as scanned images) log a warning.
2. **Split into overlapping chunks** — Each page's text is divided using a custom sliding-window chunker configured by `CHUNK_SIZE` and `CHUNK_OVERLAP` from `app/config.py` (no LangChain or LlamaIndex). Every chunk keeps `source`, `page`, and `chunk_index` metadata.
3. **Skip duplicates deterministically** — Each chunk gets a SHA-256 ID computed from its file name, page number, and chunk index (scoped by `session_id` for non-default sessions). Before calling Gemini, the pipeline checks the SQLite vector store and skips any chunk IDs that already exist.
4. **Embed in batches with retry** — New chunks are embedded in small batches using the Google Gemini API (`google-genai` SDK, `gemini-embedding-001` with `RETRIEVAL_DOCUMENT` task type). Transient rate-limit or server errors (`429`, `5xx`) are retried with exponential backoff and jitter.
5. **Persist locally in SQLite + NumPy** — Embeddings are L2-normalized to unit-length `float32` vectors and saved batch by batch into the `chunks` table inside the SQLite database at `VECTOR_DB_PATH` (default `data/store/documind.db`, WAL mode).

Run ingestion:

```powershell
# Ingest all PDFs in data/pdfs/
python scripts/ingest.py

# Or ingest a single PDF (optionally into a custom session)
python scripts/ingest.py data/pdfs/sample.pdf --session-id local-dev
```

Run the offline unit tests:

```powershell
pytest tests/test_chunking.py tests/test_vector_store.py -v
```

## Design decisions

- **Custom SQLite + NumPy vector store instead of ChromaDB**: ChromaDB pulls in native gRPC/OpenTelemetry dependencies that can be blocked by laptop security policies. Using Python's built-in `sqlite3` (WAL mode, parameterized queries, single file on disk) plus `numpy` keeps the project portable, tiny, and dependency-light.
- **Exact brute-force cosine similarity**: All stored embeddings are normalized to unit length (`float32`), so cosine similarity at query time is a plain NumPy dot product (`matrix @ query_vec`) over only the rows matching the active `session_id` (and optional `filenames` filter). Exact brute-force search is fast and simple up to roughly **100k chunks**; a larger production deployment would move to an approximate-nearest-neighbor (ANN) index (such as HNSW or IVF) or a hosted vector database.
