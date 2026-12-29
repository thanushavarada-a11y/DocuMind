"""Application configuration loaded from environment variables.

Uses ``pydantic-settings`` to read settings from the process environment
and an optional ``.env`` file in the project root, with typed defaults.
Never log or print ``Settings`` directly because it holds ``gemini_api_key``.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for the DocuMind backend and UI."""

    # Tell pydantic-settings to read values from `.env` if it exists.
    # `extra="ignore"` prevents errors if `.env` contains unrelated variables.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Gemini API key used for both embeddings and answer generation.
    # Defaults to "" so importing this module (e.g., in tests) does not fail;
    # set a real value in `.env` (local) or platform Secrets (deployment).
    gemini_api_key: str = Field(
        default="",
        description="API key for Google Gemini embeddings and LLM calls.",
    )

    # Current Gemini models (shared across ingestion, retrieval, and QA).
    embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Google Gemini model name used to generate text embeddings.",
    )
    llm_model: str = Field(
        default="gemini-3.8-flash",
        description="Google Gemini fast model name used for answer generation.",
    )
    llm_timeout_seconds: int = Field(
        default=30,
        gt=0,
        description="HTTP timeout in seconds for Gemini API calls.",
    )

    # Text chunking parameters used during PDF ingestion.
    chunk_size: int = Field(
        default=800,
        gt=0,
        description="Maximum number of characters per text chunk.",
    )
    chunk_overlap: int = Field(
        default=150,
        ge=0,
        description="Number of overlapping characters between consecutive chunks.",
    )

    # Retrieval parameters controlling how many and which chunks reach the LLM.
    top_k: int = Field(
        default=4,
        gt=0,
        description="Default number of most relevant document chunks to retrieve.",
    )
    max_top_k: int = Field(
        default=10,
        gt=0,
        description="Hard upper cap on top_k accepted by POST /ask.",
    )
    relevance_threshold: float = Field(
        default=0.55,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity score required to keep a chunk.",
    )

    # Input validation and upload safety limits (conservative defaults).
    max_file_mb: int = Field(
        default=10,
        gt=0,
        description="Maximum allowed PDF file size in megabytes.",
    )
    max_pages_per_pdf: int = Field(
        default=50,
        gt=0,
        description="Maximum allowed number of pages per uploaded PDF.",
    )
    max_docs_per_session: int = Field(
        default=10,
        gt=0,
        description="Maximum number of documents allowed per browser session.",
    )
    max_question_length: int = Field(
        default=1000,
        gt=0,
        description="Maximum allowed character length for a user question.",
    )

    # Storage paths and automatic session retention.
    vector_db_path: Path = Field(
        default=Path("data/store/documind.db"),
        description="File path for the SQLite vector store database.",
    )
    pdfs_dir: Path = Field(
        default=Path("data/pdfs"),
        description="Root directory where session-scoped PDF uploads are stored.",
    )
    session_ttl_hours: int = Field(
        default=24,
        gt=0,
        description="Age in hours after which old session PDFs and vectors are purged.",
    )

    # Rate limiting rules (slowapi syntax, e.g., '10/minute').
    rate_limit_ask: str = Field(
        default="10/minute",
        description="Per-IP rate limit for POST /ask.",
    )
    rate_limit_ingest: str = Field(
        default="5/minute",
        description="Per-IP rate limit for POST /ingest.",
    )
    rate_limit_default: str = Field(
        default="60/minute",
        description="Per-IP rate limit for lightweight endpoints.",
    )
    trust_x_forwarded_for: bool = Field(
        default=False,
        description="Trust X-Forwarded-For header for client IP (enable behind a reverse proxy).",
    )

    # Base URL used by the Streamlit UI to call the FastAPI backend.
    api_base_url: str = Field(
        default="http://127.0.0.1:8000",
        description="Base URL of the FastAPI backend.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from the environment."""
    return Settings()
