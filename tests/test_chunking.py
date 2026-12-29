"""Unit tests for DocuMind's text chunking logic.

These tests run completely offline and do not call Gemini or ChromaDB.
"""

import pytest

from app.ingestion import chunk_text


def test_short_text_returns_single_chunk() -> None:
    """Text shorter than or equal to chunk_size should produce one chunk."""
    text = "DocuMind answers questions from PDFs with citations."
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)

    assert len(chunks) == 1
    assert chunks[0] == text


def test_exact_length_text_returns_single_chunk() -> None:
    """Text whose length equals chunk_size should not be split."""
    text = "a" * 100
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)

    assert chunks == [text]


def test_overlap_between_consecutive_chunks_is_exact() -> None:
    """The end of chunk N must match the start of chunk N+1 by chunk_overlap chars."""
    # Continuous string avoids whitespace trimming changing slice boundaries.
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    chunk_size = 12
    chunk_overlap = 4

    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-chunk_overlap:] == current[:chunk_overlap]


def test_no_empty_or_whitespace_only_chunks() -> None:
    """Empty strings, whitespace strings, and sparse text produce no empty chunks."""
    assert chunk_text("", chunk_size=100, chunk_overlap=20) == []
    assert chunk_text("   \n\t   ", chunk_size=100, chunk_overlap=20) == []

    # Large block of spaces falls entirely inside one middle window.
    sparse_text = "start" + (" " * 50) + "end"
    chunks = chunk_text(sparse_text, chunk_size=20, chunk_overlap=5)

    assert len(chunks) >= 2
    assert all(chunk.strip() != "" for chunk in chunks)


def test_no_redundant_tail_chunk() -> None:
    """Sliding window stops once the end of text is reached."""
    text = "0123456789abcdefghij"  # 20 chars
    chunks = chunk_text(text, chunk_size=10, chunk_overlap=3)

    # Expected windows: [0:10], [7:17], [14:20]
    assert chunks == ["0123456789", "789abcdefg", "efghij"]


def test_invalid_chunk_parameters_raise_value_error() -> None:
    """Invalid chunk_size or chunk_overlap values fail loudly."""
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, chunk_overlap=-1)

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, chunk_overlap=10)

    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, chunk_overlap=15)
