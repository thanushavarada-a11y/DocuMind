"""FastAPI backend entrypoint for DocuMind.

Exposes session-scoped endpoints for uploading/ingesting PDFs, polling
ingestion jobs, asking grounded questions with citations, and managing
documents. Every route except ``GET /health`` requires a valid UUID
``X-Session-ID`` header.
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any
from uuid import UUID, uuid4

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from app.config import get_settings
from app.ingestion import ingest_pdf
from app.llm import (
    NOT_FOUND_MESSAGE,
    GeminiRateLimitError,
    GeminiServiceError,
    generate_answer,
)
from app.retrieval import retrieve_relevant_chunks
from app.vector_store import VectorStore

# Structured JSON logging — never logs API keys, document text, or full questions.
class _JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging() -> None:
    """Attach the structured JSON formatter to the root logger if unconfigured."""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        root.addHandler(handler)
        root.setLevel(logging.INFO)


_configure_logging()
logger = logging.getLogger(__name__)

# Allowed characters in sanitized filenames.
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_SNIPPET_CHARS = 200
_PDF_MAGIC_BYTES = b"%PDF-"

# Thread-safe in-memory ingestion job tracker (visible only to the owning session).
_jobs_lock = threading.Lock()
_ingest_jobs: dict[str, dict[str, Any]] = {}


def get_client_ip(request: Request) -> str:
    """Determine client IP, trusting ``X-Forwarded-For`` only when configured."""
    if get_settings().trust_x_forwarded_for:
        forwarded_for = request.headers.get("X-Forwarded-For", "")
        if forwarded_for.strip():
            return forwarded_for.split(",")[0].strip()

    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


def _ask_rate_limit() -> str:
    return get_settings().rate_limit_ask


def _ingest_rate_limit() -> str:
    return get_settings().rate_limit_ingest


def _default_rate_limit() -> str:
    return get_settings().rate_limit_default


limiter = Limiter(key_func=get_client_ip)


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Health check response."""

    status: str


class IngestJobAccepted(BaseModel):
    """Returned immediately after validating uploaded PDFs."""

    job_id: str
    status: str
    accepted_files: list[str]


class IngestFileResult(BaseModel):
    """Per-file outcome inside an ingestion job."""

    filename: str
    chunks_created: int
    chunks_skipped: int
    warning: str | None = None


class IngestJobStatus(BaseModel):
    """Status snapshot for a session-owned ingestion job."""

    job_id: str
    status: str
    files_processed: int
    chunks_created: int
    chunks_skipped: int
    warnings: list[str] = Field(default_factory=list)
    files: list[IngestFileResult] = Field(default_factory=list)
    error: str | None = None


class AskRequest(BaseModel):
    """Payload for asking a question over a session's uploaded PDFs."""

    question: str = Field(..., min_length=1)
    documents: list[str] | None = Field(
        default=None,
        description="Optional list of filenames to restrict search to.",
    )
    top_k: int | None = Field(default=None, ge=1)


class SourceItem(BaseModel):
    """Citation metadata returned with an answer."""

    file: str
    page: int
    snippet: str
    score: float


class AskResponse(BaseModel):
    """Answer text paired with ranked source citations."""

    answer: str
    sources: list[SourceItem]


class DocumentItem(BaseModel):
    """Document summary in a session."""

    filename: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    """List of documents belonging to the caller's session."""

    documents: list[DocumentItem]


class DeleteDocumentResponse(BaseModel):
    """Confirmation returned after deleting a document."""

    filename: str
    chunks_deleted: int
    file_deleted: bool


# ---------------------------------------------------------------------------
# Validation, sanitization, and cleanup helpers
# ---------------------------------------------------------------------------


def require_session_id(
    x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
) -> str:
    """Validate that ``X-Session-ID`` is present and is a valid UUID."""
    if not x_session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing X-Session-ID header. Provide a valid UUID.",
        )

    try:
        parsed = UUID(x_session_id.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid X-Session-ID header. Must be a valid UUID.",
        ) from exc

    # Returning the canonical UUID string prevents path traversal via headers.
    return str(parsed)


def sanitize_filename(raw_name: str) -> str:
    """Convert an uploaded filename into a safe ``.pdf`` basename."""
    if not raw_name or "\x00" in raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    # Reject path separators cleanly when validating user input.
    normalized = raw_name.replace("\\", "/")
    basename = Path(normalized).name
    cleaned = _SAFE_FILENAME_RE.sub("_", basename).strip("._")

    if not cleaned or cleaned in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    if not cleaned.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are accepted.",
        )

    return cleaned


def _resolve_session_pdf_path(session_id: str, safe_filename: str) -> Path:
    """Build a resolved path inside ``pdfs_dir/<session_id>/`` safely."""
    session_dir = (get_settings().pdfs_dir / session_id).resolve()
    target_path = (session_dir / safe_filename).resolve()

    if session_dir not in target_path.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file path.",
        )
    return target_path


def _validate_pdf_bytes(content: bytes, filename: str, max_pages: int) -> None:
    """Check real PDF magic bytes and enforce ``MAX_PAGES_PER_PDF``."""
    if not content.lstrip().startswith(_PDF_MAGIC_BYTES):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"'{filename}' is not a valid PDF file.",
        )

    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(content))
        page_count = len(reader.pages)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read '{filename}' as a valid PDF.",
        ) from exc

    if page_count > max_pages:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"'{filename}' has {page_count} pages, exceeding the "
                f"maximum of {max_pages} pages per PDF."
            ),
        )


def cleanup_expired_sessions() -> None:
    """Delete session PDF folders and vector data older than ``session_ttl_hours``."""
    settings = get_settings()
    ttl_hours = settings.session_ttl_hours
    cutoff_timestamp = time.time() - (ttl_hours * 3600)

    # 1. Remove expired rows from SQLite vector store.
    try:
        store = VectorStore(settings.vector_db_path)
        store.delete_older_than(ttl_hours)
    except Exception:
        logger.exception("Failed to purge expired vector store records.")

    # 2. Remove expired per-session folders under data/pdfs/<session_id>/.
    pdfs_root = settings.pdfs_dir
    if not pdfs_root.exists():
        return

    removed_dirs = 0
    for entry in pdfs_root.iterdir():
        if not entry.is_dir():
            continue
        try:
            if entry.stat().st_mtime < cutoff_timestamp:
                shutil.rmtree(entry)
                removed_dirs += 1
        except OSError:
            logger.warning("Failed to remove expired session directory.")

    # 3. Drop old in-memory job records if any exist.
    with _jobs_lock:
        expired_jobs = [
            job_id
            for job_id, job in _ingest_jobs.items()
            if job.get("created_at", 0.0) < cutoff_timestamp
        ]
        for job_id in expired_jobs:
            del _ingest_jobs[job_id]

    logger.info(
        "Startup cleanup complete: removed %d expired session folder(s) and %d job record(s).",
        removed_dirs,
        len(expired_jobs),
    )


def _process_ingest_job(
    job_id: str,
    session_id: str,
    saved_files: list[tuple[str, Path]],
) -> None:
    """Background worker that ingests saved PDFs and updates job status."""
    with _jobs_lock:
        job = _ingest_jobs.get(job_id)
        if job is None:
            return
        job["status"] = "processing"

    warnings: list[str] = []
    file_results: list[dict[str, Any]] = []
    total_created = 0
    total_skipped = 0
    processed = 0

    try:
        for safe_name, pdf_path in saved_files:
            summary = ingest_pdf(pdf_path, session_id=session_id)
            processed += summary.files_processed
            total_created += summary.chunks_created
            total_skipped += summary.chunks_skipped

            file_warning: str | None = None
            if summary.chunks_created == 0 and summary.chunks_skipped == 0:
                file_warning = (
                    f"No extractable text found in '{safe_name}'. "
                    "It may be a scanned/image-only PDF."
                )
                warnings.append(file_warning)

            file_results.append(
                {
                    "filename": safe_name,
                    "chunks_created": summary.chunks_created,
                    "chunks_skipped": summary.chunks_skipped,
                    "warning": file_warning,
                }
            )

        with _jobs_lock:
            job = _ingest_jobs.get(job_id)
            if job is not None:
                job.update(
                    {
                        "status": "completed",
                        "files_processed": processed,
                        "chunks_created": total_created,
                        "chunks_skipped": total_skipped,
                        "warnings": warnings,
                        "files": file_results,
                    }
                )
        logger.info(
            "Ingest job completed (job=%s, session=%s, files=%d, created=%d, skipped=%d)",
            job_id[:8],
            session_id[:8],
            processed,
            total_created,
            total_skipped,
        )

    except GeminiRateLimitError:
        logger.warning("Ingest job hit Gemini rate limit (job=%s).", job_id[:8])
        with _jobs_lock:
            job = _ingest_jobs.get(job_id)
            if job is not None:
                job["status"] = "failed"
                job["files_processed"] = processed
                job["chunks_created"] = total_created
                job["chunks_skipped"] = total_skipped
                job["warnings"] = warnings
                job["files"] = file_results
                job["error"] = (
                    "Gemini API rate limit reached. Please try again in a minute."
                )

    except Exception:
        logger.exception("Ingest job failed (job=%s).", job_id[:8])
        with _jobs_lock:
            job = _ingest_jobs.get(job_id)
            if job is not None:
                job["status"] = "failed"
                job["files_processed"] = processed
                job["chunks_created"] = total_created
                job["chunks_skipped"] = total_skipped
                job["warnings"] = warnings
                job["files"] = file_results
                job["error"] = "Failed to process uploaded PDF(s)."


# ---------------------------------------------------------------------------
# FastAPI app and lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Run expired-session cleanup when the server starts."""
    cleanup_expired_sessions()
    yield


app = FastAPI(
    title="DocuMind API",
    description="Session-scoped RAG API for PDF question answering with citations.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(
    _request: Request,
    _exc: RateLimitExceeded,
) -> JSONResponse:
    """Return a friendly HTTP 429 JSON error when slowapi rejects a request."""
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": "Too many requests. Please try again in a minute."},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return basic service health status (no session header required)."""
    return HealthResponse(status="ok")


@app.post(
    "/ingest",
    response_model=IngestJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
@limiter.limit(_ingest_rate_limit)
async def upload_documents(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    session_id: str = Depends(require_session_id),
) -> IngestJobAccepted:
    """Validate uploaded PDFs, save them under ``data/pdfs/<session_id>/``, and index async."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload at least one PDF file.",
        )

    settings = get_settings()
    max_bytes = settings.max_file_mb * 1024 * 1024

    store = VectorStore(settings.vector_db_path)
    existing_docs = {
        item["filename"] for item in store.list_documents(session_id=session_id)
    }

    staged_files: list[tuple[str, bytes]] = []
    projected_docs = set(existing_docs)

    for upload in files:
        safe_name = sanitize_filename(upload.filename or "")

        # Read up to max_bytes + 1 so oversized uploads are rejected safely.
        content = await upload.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"'{safe_name}' exceeds the maximum file size of "
                    f"{settings.max_file_mb} MB."
                ),
            )
        if not content:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"'{safe_name}' is empty.",
            )

        _validate_pdf_bytes(content, safe_name, settings.max_pages_per_pdf)
        projected_docs.add(safe_name)
        staged_files.append((safe_name, content))

    if len(projected_docs) > settings.max_docs_per_session:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Session document limit exceeded (maximum "
                f"{settings.max_docs_per_session} documents per session)."
            ),
        )

    session_dir = settings.pdfs_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    saved_files: list[tuple[str, Path]] = []
    for safe_name, content in staged_files:
        destination = _resolve_session_pdf_path(session_id, safe_name)
        destination.write_bytes(content)
        saved_files.append((safe_name, destination))

    job_id = str(uuid4())
    with _jobs_lock:
        _ingest_jobs[job_id] = {
            "job_id": job_id,
            "session_id": session_id,
            "status": "queued",
            "files_processed": 0,
            "chunks_created": 0,
            "chunks_skipped": 0,
            "warnings": [],
            "files": [],
            "error": None,
            "created_at": time.time(),
        }

    background_tasks.add_task(_process_ingest_job, job_id, session_id, saved_files)
    logger.info(
        "Queued ingest job (job=%s, session=%s, files=%d)",
        job_id[:8],
        session_id[:8],
        len(saved_files),
    )

    return IngestJobAccepted(
        job_id=job_id,
        status="queued",
        accepted_files=[name for name, _ in saved_files],
    )


@app.get("/ingest/status/{job_id}", response_model=IngestJobStatus)
@limiter.limit(_default_rate_limit)
def get_ingest_status(
    request: Request,
    job_id: str,
    session_id: str = Depends(require_session_id),
) -> IngestJobStatus:
    """Return status for an ingestion job owned by ``session_id``."""
    with _jobs_lock:
        job = _ingest_jobs.get(job_id)
        if job is None or job["session_id"] != session_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Ingestion job not found.",
            )
        snapshot = dict(job)

    return IngestJobStatus(
        job_id=snapshot["job_id"],
        status=snapshot["status"],
        files_processed=snapshot["files_processed"],
        chunks_created=snapshot["chunks_created"],
        chunks_skipped=snapshot["chunks_skipped"],
        warnings=list(snapshot["warnings"]),
        files=[IngestFileResult(**item) for item in snapshot["files"]],
        error=snapshot["error"],
    )


@app.post("/ask", response_model=AskResponse)
@limiter.limit(_ask_rate_limit)
def ask_question(
    request: Request,
    payload: AskRequest,
    session_id: str = Depends(require_session_id),
) -> AskResponse:
    """Retrieve relevant session chunks and generate a cited answer."""
    settings = get_settings()
    cleaned_question = payload.question.strip()

    if not cleaned_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be empty.",
        )
    if len(cleaned_question) > settings.max_question_length:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Question is too long (maximum {settings.max_question_length} characters)."
            ),
        )

    effective_top_k = min(payload.top_k or settings.top_k, settings.max_top_k)

    # Sanitize optional filename filters so traversal strings cannot pass through.
    safe_filenames: list[str] | None = None
    if payload.documents is not None:
        safe_filenames = [sanitize_filename(name) for name in payload.documents]

    started = time.perf_counter()
    try:
        chunks = retrieve_relevant_chunks(
            question=cleaned_question,
            top_k=effective_top_k,
            session_id=session_id,
            filenames=safe_filenames,
        )

        # Short-circuit without calling the LLM if no chunk passed the threshold.
        if not chunks:
            logger.info(
                "Ask returned not-found without LLM call (session=%s, question_len=%d)",
                session_id[:8],
                len(cleaned_question),
            )
            return AskResponse(answer=NOT_FOUND_MESSAGE, sources=[])

        answer = generate_answer(cleaned_question, chunks)

    except GeminiRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Gemini API rate limit reached. Please try again in a minute.",
        ) from exc
    except GeminiServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The AI service is temporarily unavailable. Please try again shortly.",
        ) from exc

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "Ask completed (session=%s, question_len=%d, sources=%d, latency_ms=%d)",
        session_id[:8],
        len(cleaned_question),
        len(chunks),
        elapsed_ms,
    )

    sources = [
        SourceItem(
            file=str(chunk["filename"]),
            page=int(chunk["page"]),
            snippet=str(chunk["text"])[:_MAX_SNIPPET_CHARS],
            score=round(float(chunk["score"]), 4),
        )
        for chunk in chunks
    ]
    return AskResponse(answer=answer, sources=sources)


@app.get("/documents", response_model=DocumentsResponse)
@limiter.limit(_default_rate_limit)
def list_documents(
    request: Request,
    session_id: str = Depends(require_session_id),
) -> DocumentsResponse:
    """List documents and chunk counts stored for ``session_id``."""
    store = VectorStore(get_settings().vector_db_path)
    items = store.list_documents(session_id=session_id)
    return DocumentsResponse(
        documents=[DocumentItem(**item) for item in items]
    )


@app.delete("/documents/{filename}", response_model=DeleteDocumentResponse)
@limiter.limit(_default_rate_limit)
def delete_document(
    request: Request,
    filename: str,
    session_id: str = Depends(require_session_id),
) -> DeleteDocumentResponse:
    """Delete a document's vectors and saved PDF file for ``session_id``."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )
    safe_name = sanitize_filename(filename)

    settings = get_settings()
    store = VectorStore(settings.vector_db_path)
    chunks_deleted = store.delete_document(session_id=session_id, filename=safe_name)

    file_deleted = False
    pdf_path = _resolve_session_pdf_path(session_id, safe_name)
    if pdf_path.exists():
        pdf_path.unlink()
        file_deleted = True

    if chunks_deleted == 0 and not file_deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{safe_name}' was not found in this session.",
        )

    logger.info(
        "Document deleted (session=%s, chunks_deleted=%d, file_deleted=%s)",
        session_id[:8],
        chunks_deleted,
        file_deleted,
    )
    return DeleteDocumentResponse(
        filename=safe_name,
        chunks_deleted=chunks_deleted,
        file_deleted=file_deleted,
    )
