"""LLM answer generation module.

Future responsibility:
- Build a grounded prompt combining the user's question and the retrieved
  document chunks (with source file names and page numbers).
- Call the Google Gemini API to generate an accurate, concise answer.
- Ensure every answer includes citations referencing the exact source file
  name and page number.
"""

from typing import Any


def build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks and the question into a grounded RAG prompt."""
    pass


def generate_answer(
    question: str,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate an answer with citations using the Google Gemini LLM."""
    pass
