"""Application configuration loaded from environment variables.

Uses ``pydantic-settings`` to read settings from the process environment
and an optional ``.env`` file in the project root, with typed defaults.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for the DocuMind backend."""

    # Tell pydantic-settings to read values from `.env` if it exists.
    # `extra="ignore"` prevents errors if `.env` contains unrelated variables.
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Gemini API key used for both embeddings and answer generation.
    # Defaults to "" so importing this module (e.g., in tests) does not fail;
    # set a real value in your `.env` file before calling the Gemini API.
    gemini_api_key: str = Field(
        default="",
        description="API key for Google Gemini embeddings and LLM calls.",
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

    # Retrieval parameter controlling how many chunks are passed to the LLM.
    top_k: int = Field(
        default=4,
        gt=0,
        description="Number of most relevant document chunks to retrieve.",
    )

    # Local directory where ChromaDB persists its vector index on disk.
    chroma_dir: Path = Field(
        default=Path("data/chroma_db"),
        description="Directory path for ChromaDB persistent local storage.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from the environment."""
    return Settings()
