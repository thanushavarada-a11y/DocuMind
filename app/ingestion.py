"""PDF ingestion pipeline.

Future responsibility:
- Extract text page by page from uploaded PDF files (preserving page numbers
  and file names for citations).
- Split extracted text into overlapping chunks using the configured
  ``CHUNK_SIZE`` and ``CHUNK_OVERLAP``.
- Generate embeddings via the Google Gemini API (no local ML models).
- Store chunks, embeddings, and citation metadata in the persistent ChromaDB
  collection.
"""

from pathlib import Path
from typing import Any


def extract_pages_from_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract text and 1-based page metadata from a PDF file."""
    pass


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[dict[str, Any]]:
    """Split extracted page texts into overlapping chunks with metadata."""
    pass


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Create vector embeddings for a batch of texts using the Gemini API."""
    pass


def ingest_pdf(pdf_path: Path) -> int:
    """Run the full ingestion pipeline for one PDF and return chunk count."""
    pass
