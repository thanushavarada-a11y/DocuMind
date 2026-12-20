"""FastAPI backend entrypoint for DocuMind.

Future responsibility:
- Initialize the FastAPI application and wire up configuration.
- Expose a health check endpoint.
- Expose a PDF upload/ingestion endpoint that saves files to ``data/pdfs/``
  and triggers the ingestion pipeline.
- Expose a question-answering endpoint that runs retrieval + Gemini LLM
  generation and returns the answer with citations (file name + page number).
"""

from typing import Any


def health_check() -> dict[str, str]:
    """Return basic service health status."""
    pass


def upload_document(file: Any) -> dict[str, Any]:
    """Accept an uploaded PDF, persist it, and index it into ChromaDB."""
    pass


def ask_question(question: str) -> dict[str, Any]:
    """Answer a user question using retrieved PDF chunks and citations."""
    pass
