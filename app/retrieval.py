"""Vector retrieval module for DocuMind.

Embeds incoming user questions with the same Gemini embedding model used
during ingestion—specifically with ``task_type="RETRIEVAL_QUERY"`` to pair
with ingestion's ``task_type="RETRIEVAL_DOCUMENT"``—then searches the
session-scoped SQLite + NumPy ``VectorStore`` and filters by a configurable
cosine-similarity relevance threshold.
"""

from collections.abc import Sequence
import logging
import random
import time
from typing import Any

from app.llm import GeminiRateLimitError, GeminiServiceError
from app.vector_store import DEFAULT_SESSION_ID, VectorStore

logger = logging.getLogger(__name__)

# Retry settings for transient Gemini embedding failures.
DEFAULT_MAX_RETRIES: int = 4
DEFAULT_BASE_BACKOFF_SECONDS: float = 2.0
DEFAULT_MAX_BACKOFF_SECONDS: float = 30.0
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def _create_embedding_client() -> tuple[Any, str]:
    """Create a Gemini client configured with timeout and embedding model name.

    Never logs or prints the API key.
    """
    from app.config import get_settings
    from google import genai
    from google.genai import types

    settings = get_settings()
    if not settings.gemini_api_key.strip():
        raise GeminiServiceError(
            "GEMINI_API_KEY is not configured. Set it in your environment."
        )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=settings.llm_timeout_seconds * 1000),
    )
    return client, settings.embedding_model


def embed_query(
    question: str,
    client: Any | None = None,
    model_name: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_backoff: float = DEFAULT_BASE_BACKOFF_SECONDS,
    max_backoff: float = DEFAULT_MAX_BACKOFF_SECONDS,
) -> list[float]:
    """Generate a query embedding using ``task_type='RETRIEVAL_QUERY'``."""
    from google.genai import errors, types

    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    if client is None or model_name is None:
        default_client, default_model = _create_embedding_client()
        client = client or default_client
        model_name = model_name or default_model

    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=model_name,
                contents=cleaned_question,
                # RETRIEVAL_QUERY pairs with RETRIEVAL_DOCUMENT used during ingestion.
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            )
            if not response.embeddings:
                raise GeminiServiceError("Gemini returned no query embedding.")
            return list(response.embeddings[0].values)

        except errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            is_retryable = status_code in RETRYABLE_STATUS_CODES

            if not is_retryable or attempt >= max_retries:
                logger.warning(
                    "Gemini query embedding failed (status=%s, attempt=%d/%d).",
                    status_code,
                    attempt + 1,
                    max_retries + 1,
                )
                if status_code == 429:
                    raise GeminiRateLimitError(
                        "Gemini API rate limit reached. Please try again in a minute."
                    ) from exc
                raise GeminiServiceError(
                    "The embedding service is temporarily unavailable."
                ) from exc

            delay = min(base_backoff * (2**attempt), max_backoff)
            wait_seconds = delay + random.uniform(0.0, 1.0)
            logger.warning(
                "Gemini query embedding status %s on attempt %d/%d; retrying in %.1fs.",
                status_code,
                attempt + 1,
                max_retries + 1,
                wait_seconds,
            )
            time.sleep(wait_seconds)

        except TimeoutError as exc:
            if attempt >= max_retries:
                raise GeminiServiceError(
                    "The query embedding request timed out."
                ) from exc
            delay = min(base_backoff * (2**attempt), max_backoff)
            time.sleep(delay + random.uniform(0.0, 1.0))

    raise GeminiServiceError("Exceeded maximum retries while embedding query.")


def retrieve_relevant_chunks(
    question: str,
    top_k: int | None = None,
    session_id: str = DEFAULT_SESSION_ID,
    filenames: Sequence[str] | None = None,
    threshold: float | None = None,
    store: VectorStore | None = None,
    query_embedding: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks passing the relevance threshold.

    Returns an empty list if no stored chunk meets ``threshold``.
    Accepts optional ``store`` and ``query_embedding`` overrides so unit tests
    and evaluation sweeps can run cleanly without repeated API calls.
    """
    from app.config import get_settings

    settings = get_settings()
    effective_top_k = top_k if top_k is not None else settings.top_k
    effective_threshold = (
        threshold if threshold is not None else settings.relevance_threshold
    )
    active_store = store if store is not None else VectorStore(settings.vector_db_path)

    vector = (
        list(query_embedding)
        if query_embedding is not None
        else embed_query(question)
    )

    candidates = active_store.query(
        embedding=vector,
        top_k=effective_top_k,
        session_id=session_id,
        filenames=filenames,
    )

    passed = [chunk for chunk in candidates if chunk["score"] >= effective_threshold]
    logger.info(
        "Retrieved %d candidate(s), %d passed threshold=%.2f (session=%s)",
        len(candidates),
        len(passed),
        effective_threshold,
        session_id[:8],
    )
    return passed
