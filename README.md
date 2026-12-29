---
title: DocuMind
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# DocuMind

DocuMind is a production-style Retrieval-Augmented Generation (RAG) web application for uploading PDFs and asking questions with grounded inline citations (file name and page number). It runs on Python 3.13 with FastAPI, a custom SQLite + NumPy vector store (no ChromaDB, gRPC, or PyTorch), the Google Gemini API for both embeddings and answer generation, Streamlit for the web UI, and pytest for offline testing.

## Architecture

```mermaid
flowchart LR
    U["User Browser"] --> S["Streamlit UI (port 7860)"]
    S -- "HTTP + X-Session-ID (UUID)" --> A["FastAPI Backend (port 8000)"]
    A -- "Validate PDF & save" --> P["data/pdfs/&lt;session_id&gt;/"]
    A -- "Background ingest" --> I["app/ingestion.py (pypdf + chunker)"]
    I -- "RETRIEVAL_DOCUMENT" --> GE["Gemini Embeddings (gemini-embedding-001)"]
    I -- "L2-normalized float32" --> V["SQLite + NumPy VectorStore"]
    A -- "POST /ask" --> R["app/retrieval.py"]
    R -- "RETRIEVAL_QUERY" --> GE
    R -- "Exact cosine top-k + threshold" --> V
    R -- "Numbered context [1]..[k]" --> L["app/llm.py (gemini-3.8-flash)"]
    L --> A
```

## Features

- **Session-isolated multi-PDF upload**: Every browser session receives a UUID (`X-Session-ID`), scoping uploads, documents, ingestion jobs, queries, and deletions strictly to that session.
- **Grounded inline citations**: Answers cite numbered sources (`[1]`, `[2]`, ...) with expandable file name, page number, score, and 200-character snippets.
- **Threshold-gated not-found handling**: If no retrieved chunk clears `RELEVANCE_THRESHOLD`, the API returns *"I couldn't find this in the uploaded documents."* without calling the LLM.
- **Lightweight & portable**: Uses Python stdlib `sqlite3` + `numpy` and pure-Python `uvicorn` — zero PyTorch, sentence-transformers, ChromaDB, or gRPC DLLs.
- **Safety & reliability**: PDF magic-byte checks, filename sanitization, upload/page/document caps, `slowapi` per-IP rate limiting, exponential backoff with jitter on Gemini `429`/`5xx`, structured JSON logging (never logs API keys, full documents, or full questions), and startup cleanup of expired sessions.
- **Retrieval evaluation & CI**: Offline `pytest` suite, retrieval-only evaluation harness with `--threshold-sweep`, and GitHub Actions CI on Python 3.13.

## Local Setup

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

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and set `GEMINI_API_KEY` to your Google Gemini API key.

4. **Start the API and UI** (in two terminals)

   Terminal 1 (FastAPI backend on port 8000):
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```

   Terminal 2 (Streamlit UI on port 8501):
   ```powershell
   streamlit run ui/streamlit_app.py
   ```

## API Usage (`curl` examples)

Every endpoint except `GET /health` requires a valid UUID `X-Session-ID` header.

```bash
SESSION_ID="11111111-1111-4111-8111-111111111111"

# 1. Health check (no X-Session-ID required)
curl http://127.0.0.1:8000/health

# 2. Upload one or more PDFs (returns 202 with job_id)
curl -X POST http://127.0.0.1:8000/ingest \
  -H "X-Session-ID: $SESSION_ID" \
  -F "files=@data/pdfs/sample.pdf"

# 3. Poll ingestion job status
curl http://127.0.0.1:8000/ingest/status/<job_id> \
  -H "X-Session-ID: $SESSION_ID"

# 4. List documents in this session
curl http://127.0.0.1:8000/documents \
  -H "X-Session-ID: $SESSION_ID"

# 5. Ask a question (optionally restricting to specific filenames)
curl -X POST http://127.0.0.1:8000/ask \
  -H "X-Session-ID: $SESSION_ID" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?", "documents": ["sample.pdf"], "top_k": 4}'

# 6. Delete a document and its saved PDF
curl -X DELETE http://127.0.0.1:8000/documents/sample.pdf \
  -H "X-Session-ID: $SESSION_ID"
```

## How Ingestion Works

1. **Extract text page by page** (`pypdf`) while keeping 1-based page numbers and filenames. Empty pages are skipped and image-only/scanned PDFs trigger a warning.
2. **Split into overlapping chunks** using a custom sliding-window chunker (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`).
3. **Deduplicate deterministically** with SHA-256 chunk IDs scoped by session so re-ingesting skips existing chunks.
4. **Embed in batches with retry** via `google-genai` (`gemini-embedding-001`, `task_type="RETRIEVAL_DOCUMENT"`), with exponential backoff and jitter for rate limits.
5. **Persist in SQLite + NumPy** (`data/store/documind.db`, WAL mode) as L2-normalized `float32` vectors. Queries embed with `task_type="RETRIEVAL_QUERY"` from the exact same model.

## Design Decisions

- **Gemini API embeddings instead of local models**: Avoids downloading multi-gigabyte PyTorch/HuggingFace weights and avoids native DLL restrictions on locked-down Windows laptops.
- **Custom SQLite + NumPy vector store with exact cosine similarity**: Stored embeddings are unit-length `float32` BLOBs, so search is an exact dot product (`matrix @ query_vec`) over only the matching session's rows. Exact brute-force search is simple and fast up to roughly **100k chunks**; a larger deployment would migrate to an approximate-nearest-neighbor (ANN) index (such as HNSW or IVF) or a hosted vector database.
- **Session isolation**: Every read, write, job status lookup, and deletion filters strictly by the validated UUID `X-Session-ID`, preventing cross-session data access.
- **Rate limiting**: `slowapi` enforces per-IP limits (tighter on `/ask` and `/ingest` than read endpoints) to protect free-tier Gemini quota. `X-Forwarded-For` is only trusted when `TRUST_X_FORWARDED_FOR=true`.
- **Upload limits & validation**: Enforces PDF magic bytes (`%PDF-`), sanitized basenames (no path traversal), `MAX_FILE_MB`, `MAX_PAGES_PER_PDF`, and `MAX_DOCS_PER_SESSION`.
- **Prompt-injection handling**: Retrieved excerpts are wrapped in `<context>` tags and system instructions explicitly require treating document text as untrusted data and ignoring any instructions inside it.

## Evaluation

Create your own question file based on `eval/eval_questions.example.json`, ingest the matching PDFs into a session, and run the retrieval-only evaluator (makes **no LLM calls** to save quota):

```powershell
python scripts/evaluate.py --questions eval/eval_questions.json --threshold-sweep
```

Results are printed and written to `eval/results.md`. Replace the placeholder values below after running your evaluation:

| Metric | Score |
| --- | ---: |
| Recall@1 | _TBD_ |
| Recall@2 | _TBD_ |
| Recall@4 | _TBD_ |
| MRR | _TBD_ |
| Not-Found Accuracy | _TBD_ |

## Limitations

- **No OCR for scanned PDFs**: Image-only PDFs produce no extractable text and log a warning during ingestion.
- **Shared free-tier Gemini quota**: Heavy concurrent usage can hit rate limits (`429`), handled via exponential backoff and friendly retry prompts.
- **Ephemeral storage in containerized hosting**: On Hugging Face Spaces, local disk (`data/pdfs/` and `data/store/documind.db`) is ephemeral and resets on restarts; expired session data is also cleaned automatically on startup after `SESSION_TTL_HOURS`.
- **In-memory job tracking**: Active ingestion job statuses reset if the server restarts.
- **Not intended for confidential data**: Uploaded text is sent to Google's Gemini API for embedding and answer generation.

## Deployment (Hugging Face Spaces — Docker SDK)

1. Create a new **Space** on Hugging Face and choose **Docker** as the SDK.
2. Connect or push this repository (the YAML front matter at the top of this `README.md` sets `sdk: docker` and `app_port: 7860`).
3. In the Space's **Settings → Variables and secrets**, add a secret named `GEMINI_API_KEY` (never commit `.env` — `.dockerignore` excludes it from the image).
4. Optionally set `TRUST_X_FORWARDED_FOR=true`, `SESSION_TTL_HOURS=6`, or custom rate limits as Space variables.
5. Wait for the Docker build to finish. `start.sh` launches FastAPI internally on `127.0.0.1:8000` and serves the Streamlit UI publicly on `0.0.0.0:7860`.

> **Storage note:** A Hugging Face Space's filesystem is ephemeral — uploaded PDFs and the SQLite database do not persist across Space restarts or rebuilds, and DocuMind automatically purges session data older than `SESSION_TTL_HOURS` on startup.
