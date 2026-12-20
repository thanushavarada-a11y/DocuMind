"""Vector retrieval module.

Future responsibility:
- Connect to the local persistent ChromaDB collection.
- Embed incoming user questions using the same Google Gemini embedding model
  used during ingestion.
- Query ChromaDB for the ``TOP_K`` most relevant text chunks and return their
  content alongside citation metadata (file name and page number).
"""

from typing import Any


def get_chroma_collection(collection_name: str = "documind") -> Any:
    """Open or create the persistent ChromaDB collection."""
    pass


def embed_query(question: str) -> list[float]:
    """Generate a query embedding for a user question via the Gemini API."""
    pass


def retrieve_relevant_chunks(
    question: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Return the top-k matching chunks with file name and page citations."""
    pass
