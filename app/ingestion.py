"""PDF ingestion pipeline for DocuMind.

Pipeline steps:
1. Extract text page by page from PDF files using ``pypdf`` (keeping 1-based
   page numbers and source file names for citations).
2. Split each page's text into overlapping character chunks using ``CHUNK_SIZE``
   and ``CHUNK_OVERLAP`` from ``config.py`` (no LangChain/LlamaIndex).
3. Compute deterministic SHA-256 chunk IDs from filename + page + chunk index
   (scoped by ``session_id`` for non-default sessions) so re-running ingestion
   skips already-indexed chunks instead of duplicating.
4. Generate embeddings in small batches via the Google Gemini API
   (``google-genai`` SDK, ``gemini-embedding-001``) with exponential backoff
   for free-tier rate limits. No local ML models or PyTorch are used.
5. Persist chunks, normalized ``float32`` embeddings, and metadata in the
   local SQLite + NumPy vector store at ``VECTOR_DB_PATH``.
"""

from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import random
import time
from typing import Any

logger = logging.getLogger(__name__)

# Default session name used when no explicit session_id is supplied.
DEFAULT_SESSION_ID: str = "local-dev"

# Small batch size keeps requests gentle on Gemini free-tier RPM/TPM limits.
DEFAULT_BATCH_SIZE: int = 16

# Retry settings for transient errors such as HTTP 429 (rate limit) or 5xx.
DEFAULT_MAX_RETRIES: int = 5
DEFAULT_BASE_BACKOFF_SECONDS: float = 2.0
DEFAULT_MAX_BACKOFF_SECONDS: float = 60.0
DEFAULT_BATCH_DELAY_SECONDS: float = 0.5
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


@dataclass
class IngestionSummary:
    """Summary counts produced by ingesting one or more PDF files."""

    files_processed: int = 0
    chunks_created: int = 0
    chunks_skipped: int = 0

    def __add__(self, other: "IngestionSummary") -> "IngestionSummary":
        """Combine two summaries by summing their counters."""
        return IngestionSummary(
            files_processed=self.files_processed + other.files_processed,
            chunks_created=self.chunks_created + other.chunks_created,
            chunks_skipped=self.chunks_skipped + other.chunks_skipped,
        )


def make_chunk_id(
    source: str,
    page: int,
    chunk_index: int,
    session_id: str = DEFAULT_SESSION_ID,
) -> str:
    """Return a deterministic ID for a chunk based on its source coordinates.

    For the default ``"local-dev"`` session the key stays
    ``"{source}::p{page}::c{chunk_index}"``. Other sessions include their
    ``session_id`` prefix so two sessions can ingest files with the same name
    without colliding on the SQLite ``PRIMARY KEY``.
    """
    raw_key = f"{source}::p{page}::c{chunk_index}"
    if session_id != DEFAULT_SESSION_ID:
        raw_key = f"{session_id}::{raw_key}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def extract_pages_from_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract non-empty text pages and 1-based page metadata from a PDF.

    Args:
        pdf_path: Path to a local PDF file.

    Returns:
        A list of dicts, each containing ``source`` (file name), ``page``
        (1-based page number), and ``text`` (stripped extracted text).
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.name}")

    # Lazy import keeps pure-Python unit tests (e.g., chunking tests) fast.
    from pypdf import PdfReader

    logger.info("Reading PDF: %s", pdf_path.name)
    reader = PdfReader(str(pdf_path))

    pages: list[dict[str, Any]] = []
    # start=1 so page numbers match what a human sees in a PDF viewer.
    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = raw_text.strip()

        if not cleaned_text:
            logger.debug(
                "Skipping empty page %d in %s",
                page_number,
                pdf_path.name,
            )
            continue

        pages.append(
            {
                "source": pdf_path.name,
                "page": page_number,
                "text": cleaned_text,
            }
        )

    if not pages:
        logger.warning(
            "No extractable text found in %s. It may be a scanned/image-only PDF.",
            pdf_path.name,
        )
    else:
        logger.info(
            "Extracted %d non-empty page(s) out of %d from %s",
            len(pages),
            len(reader.pages),
            pdf_path.name,
        )

    return pages


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a string into overlapping fixed-size character chunks.

    This sliding-window algorithm steps forward by ``chunk_size - chunk_overlap``
    characters each iteration so consecutive chunks share ``chunk_overlap``
    characters of context. Empty or whitespace-only chunks are never returned.

    Args:
        text: Input text to split.
        chunk_size: Maximum number of characters in each chunk (must be > 0).
        chunk_overlap: Number of overlapping characters between consecutive
            chunks (must satisfy ``0 <= chunk_overlap < chunk_size``).

    Returns:
        Ordered list of non-empty text chunks.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})"
        )

    cleaned = text.strip()
    if not cleaned:
        return []

    # Short text fits in a single chunk without slicing.
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunk = cleaned[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop once we reach the end of the text to avoid redundant tail slices.
        if end == len(cleaned):
            break

        start += step

    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
    session_id: str = DEFAULT_SESSION_ID,
) -> list[dict[str, Any]]:
    """Split extracted page dicts into overlapping chunks with metadata.

    Each returned chunk carries:
    - ``id``: deterministic SHA-256 chunk ID
    - ``text``: chunk content string
    - ``metadata``: ``source`` (filename), ``page`` (1-based), ``chunk_index`` (0-based)
    """
    chunk_records: list[dict[str, Any]] = []

    for page_record in pages:
        source = str(page_record["source"])
        page_number = int(page_record["page"])
        page_text = str(page_record.get("text", ""))

        page_chunks = chunk_text(page_text, chunk_size, chunk_overlap)
        for chunk_index, content in enumerate(page_chunks):
            chunk_records.append(
                {
                    "id": make_chunk_id(
                        source,
                        page_number,
                        chunk_index,
                        session_id=session_id,
                    ),
                    "text": content,
                    "metadata": {
                        "source": source,
                        "page": page_number,
                        "chunk_index": chunk_index,
                    },
                }
            )

    return chunk_records


def _embed_batch_with_retry(
    client: Any,
    model_name: str,
    batch: list[str],
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
) -> list[list[float]]:
    """Embed one batch of texts with exponential backoff on rate limits."""
    from google.genai import errors, types

    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=model_name,
                contents=batch,
                # RETRIEVAL_DOCUMENT optimizes vectors for document indexing.
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            vectors = [list(item.values) for item in response.embeddings]

            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings from Gemini, got {len(vectors)}"
                )
            return vectors

        except errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            is_retryable = status_code in RETRYABLE_STATUS_CODES

            if not is_retryable or attempt >= max_retries:
                logger.error(
                    "Gemini embedding request failed permanently (status=%s, attempt=%d/%d).",
                    status_code,
                    attempt + 1,
                    max_retries + 1,
                )
                if status_code == 429:
                    from app.llm import GeminiRateLimitError

                    raise GeminiRateLimitError(
                        "Gemini API rate limit reached. Please try again in a minute."
                    ) from exc
                raise

            # Exponential backoff with random jitter to avoid retry storms.
            delay = min(base_backoff * (2**attempt), max_backoff)
            jitter = random.uniform(0.0, 1.0)
            wait_seconds = delay + jitter

            logger.warning(
                "Gemini API returned status %s on attempt %d/%d; retrying in %.1fs...",
                status_code,
                attempt + 1,
                max_retries + 1,
                wait_seconds,
            )
            time.sleep(wait_seconds)

    raise RuntimeError("Exceeded maximum retries while generating embeddings.")


def _create_gemini_client() -> tuple[Any, str]:
    """Build a Gemini API client and return ``(client, embedding_model_name)``.

    Reads ``GEMINI_API_KEY`` and ``EMBEDDING_MODEL`` from ``app.config``.
    Never logs or prints the API key.
    """
    from app.config import get_settings
    from google import genai
    from google.genai import types

    settings = get_settings()
    if not settings.gemini_api_key.strip():
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it in your .env file before ingesting."
        )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=settings.llm_timeout_seconds * 1000),
    )
    return client, settings.embedding_model


def embed_texts(
    texts: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Create vector embeddings for texts in batches using the Gemini API.

    Reads ``GEMINI_API_KEY`` and ``EMBEDDING_MODEL`` via ``app.config``.
    Never logs or prints the API key.
    """
    if not texts:
        return []
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    client, model_name = _create_gemini_client()

    all_embeddings: list[list[float]] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        logger.info(
            "Embedding batch %d/%d (%d chunk(s)) using %s",
            batch_idx,
            total_batches,
            len(batch),
            model_name,
        )
        batch_vectors = _embed_batch_with_retry(client, model_name, batch)
        all_embeddings.extend(batch_vectors)

        # Gentle pause between batches reduces free-tier rate-limit errors.
        if batch_idx < total_batches:
            time.sleep(DEFAULT_BATCH_DELAY_SECONDS)

    return all_embeddings


def ingest_pdf(
    pdf_path: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    session_id: str = DEFAULT_SESSION_ID,
) -> IngestionSummary:
    """Run the full ingestion pipeline for one PDF file.

    Skips chunks whose deterministic IDs are already stored in the vector
    store for ``session_id`` so re-running ingestion is safe and avoids
    wasting Gemini API quota.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    from app.config import get_settings
    from app.vector_store import VectorStore

    settings = get_settings()
    pages = extract_pages_from_pdf(pdf_path)

    if not pages:
        return IngestionSummary(files_processed=1, chunks_created=0, chunks_skipped=0)

    chunk_records = chunk_pages(
        pages=pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        session_id=session_id,
    )
    logger.info("Created %d chunk(s) from %s", len(chunk_records), pdf_path.name)

    store = VectorStore(settings.vector_db_path)
    all_ids = [record["id"] for record in chunk_records]
    existing = store.existing_ids(all_ids, session_id=session_id)

    new_chunks = [record for record in chunk_records if record["id"] not in existing]
    skipped_count = len(chunk_records) - len(new_chunks)

    if skipped_count > 0:
        logger.info(
            "Skipping %d chunk(s) from %s already present in vector store (session '%s')",
            skipped_count,
            pdf_path.name,
            session_id,
        )

    if not new_chunks:
        logger.info("No new chunks to embed for %s", pdf_path.name)
        return IngestionSummary(
            files_processed=1,
            chunks_created=0,
            chunks_skipped=skipped_count,
        )

    # Embed and write one batch at a time using one shared client so partial
    # progress is preserved if a later batch hits a daily quota error.
    client, model_name = _create_gemini_client()
    total_batches = (len(new_chunks) + batch_size - 1) // batch_size
    created_count = 0

    for batch_idx, start in enumerate(range(0, len(new_chunks), batch_size), start=1):
        batch = new_chunks[start : start + batch_size]
        texts = [item["text"] for item in batch]

        logger.info(
            "Embedding batch %d/%d (%d chunk(s)) for %s using %s",
            batch_idx,
            total_batches,
            len(batch),
            pdf_path.name,
            model_name,
        )
        embeddings = _embed_batch_with_retry(client, model_name, texts)

        rows_to_store = [
            {
                "id": item["id"],
                "filename": item["metadata"]["source"],
                "page": item["metadata"]["page"],
                "chunk_index": item["metadata"]["chunk_index"],
                "text": item["text"],
                "embedding": embedding,
            }
            for item, embedding in zip(batch, embeddings, strict=True)
        ]
        inserted = store.add_chunks(rows_to_store, session_id=session_id)
        created_count += inserted
        skipped_count += len(batch) - inserted

        logger.info(
            "Stored %d/%d new chunk(s) from %s in vector store",
            created_count,
            len(new_chunks),
            pdf_path.name,
        )

        # Gentle pause between batches reduces free-tier rate-limit errors.
        if batch_idx < total_batches:
            time.sleep(DEFAULT_BATCH_DELAY_SECONDS)

    return IngestionSummary(
        files_processed=1,
        chunks_created=created_count,
        chunks_skipped=skipped_count,
    )


def ingest_directory(
    pdf_dir: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    session_id: str = DEFAULT_SESSION_ID,
) -> IngestionSummary:
    """Ingest every PDF file inside ``pdf_dir`` and return combined counts."""
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", pdf_dir)
        return IngestionSummary()

    logger.info("Found %d PDF file(s) in %s", len(pdf_files), pdf_dir)
    total = IngestionSummary()

    for pdf_file in pdf_files:
        file_summary = ingest_pdf(
            pdf_file,
            batch_size=batch_size,
            session_id=session_id,
        )
        total = total + file_summary

    return total
