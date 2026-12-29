"""Unit tests for DocuMind's custom SQLite + NumPy VectorStore.

Uses temporary SQLite databases and tiny synthetic vectors so all tests run
completely offline with no API key or network calls.
"""

import math
from pathlib import Path
from typing import Any

import pytest

from app.vector_store import VectorStore


def _make_chunk(
    chunk_id: str,
    text: str,
    embedding: list[float],
    filename: str = "doc_a.pdf",
    page: int = 1,
    chunk_index: int = 0,
) -> dict[str, Any]:
    """Helper to build a chunk dict matching VectorStore.add_chunks."""
    return {
        "id": chunk_id,
        "filename": filename,
        "page": page,
        "chunk_index": chunk_index,
        "text": text,
        "embedding": embedding,
    }


def test_nearest_vector_ranks_first_and_scores_are_cosine(tmp_path: Path) -> None:
    """Query returns highest cosine similarity first, even for unnormalized inputs."""
    store = VectorStore(tmp_path / "nested" / "test.db")
    store.add_chunks(
        [
            _make_chunk("c1", "exact match", [2.0, 0.0, 0.0], page=1, chunk_index=0),
            _make_chunk("c2", "angled match", [1.0, 1.0, 0.0], page=1, chunk_index=1),
            _make_chunk("c3", "orthogonal", [0.0, 1.0, 0.0], page=2, chunk_index=0),
        ]
    )

    results = store.query([10.0, 0.0, 0.0], top_k=3)

    assert [item["text"] for item in results] == [
        "exact match",
        "angled match",
        "orthogonal",
    ]
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert results[1]["score"] == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-5)
    assert results[2]["score"] == pytest.approx(0.0, abs=1e-5)
    assert results[0]["filename"] == "doc_a.pdf"
    assert results[0]["page"] == 1
    assert results[0]["chunk_index"] == 0


def test_adding_same_ids_twice_does_not_duplicate(tmp_path: Path) -> None:
    """Re-inserting existing IDs is ignored and does not increase count."""
    store = VectorStore(tmp_path / "test.db")
    chunks = [
        _make_chunk("id-1", "first", [1.0, 0.0, 0.0], chunk_index=0),
        _make_chunk("id-2", "second", [0.0, 1.0, 0.0], chunk_index=1),
    ]

    assert store.add_chunks(chunks) == 2
    assert store.add_chunks(chunks) == 0
    assert store.count() == 2
    assert store.existing_ids(["id-1", "id-2", "id-3"]) == {"id-1", "id-2"}


def test_session_isolation_prevents_cross_session_access_and_deletion(
    tmp_path: Path,
) -> None:
    """Session B cannot see, count, list, query, or delete Session A's chunks."""
    store = VectorStore(tmp_path / "test.db")
    store.add_chunks(
        [_make_chunk("a-1", "secret A", [1.0, 0.0, 0.0], filename="a.pdf")],
        session_id="session-a",
    )
    store.add_chunks(
        [_make_chunk("b-1", "data B", [1.0, 0.0, 0.0], filename="b.pdf")],
        session_id="session-b",
    )

    assert store.count(session_id="session-a") == 1
    assert store.count(session_id="session-b") == 1
    assert store.existing_ids(["a-1", "b-1"], session_id="session-b") == {"b-1"}

    docs_b = store.list_documents(session_id="session-b")
    assert docs_b == [{"filename": "b.pdf", "chunk_count": 1}]

    results_b = store.query([1.0, 0.0, 0.0], top_k=5, session_id="session-b")
    assert [item["text"] for item in results_b] == ["data B"]

    # Attempting to delete Session A's file while scoped to Session B does nothing.
    assert store.delete_document(session_id="session-b", filename="a.pdf") == 0
    assert store.count(session_id="session-a") == 1


def test_filename_filtering(tmp_path: Path) -> None:
    """Query restricts similarity search to the requested filenames."""
    store = VectorStore(tmp_path / "test.db")
    store.add_chunks(
        [
            _make_chunk("c1", "from A", [1.0, 0.0, 0.0], filename="alpha.pdf"),
            _make_chunk("c2", "from B", [0.9, 0.1, 0.0], filename="beta.pdf"),
            _make_chunk("c3", "from C", [0.8, 0.2, 0.0], filename="gamma.pdf"),
        ]
    )

    filtered = store.query([1.0, 0.0, 0.0], top_k=5, filenames=["beta.pdf", "gamma.pdf"])
    assert [item["filename"] for item in filtered] == ["beta.pdf", "gamma.pdf"]

    empty = store.query([1.0, 0.0, 0.0], top_k=5, filenames=[])
    assert empty == []


def test_delete_document_removes_only_target_file(tmp_path: Path) -> None:
    """delete_document removes all chunks for one file and keeps others."""
    store = VectorStore(tmp_path / "test.db")
    store.add_chunks(
        [
            _make_chunk("c1", "keep me", [1.0, 0.0, 0.0], filename="keep.pdf", page=1),
            _make_chunk("c2", "drop 1", [0.0, 1.0, 0.0], filename="drop.pdf", page=1),
            _make_chunk("c3", "drop 2", [0.0, 0.0, 1.0], filename="drop.pdf", page=2),
        ]
    )

    deleted = store.delete_document(session_id="local-dev", filename="drop.pdf")
    assert deleted == 2
    assert store.count() == 1
    assert store.list_documents() == [{"filename": "keep.pdf", "chunk_count": 1}]


def test_dimension_mismatch_raises_value_error(tmp_path: Path) -> None:
    """Mismatched embedding dimensions fail loudly on insert and query."""
    store = VectorStore(tmp_path / "test.db")

    # Conflicting dimensions within a single batch fail before inserting anything.
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.add_chunks(
            [
                _make_chunk("c1", "three-d", [1.0, 0.0, 0.0]),
                _make_chunk("c2", "four-d", [1.0, 0.0, 0.0, 0.0]),
            ]
        )
    assert store.count() == 0

    # Store a valid 3D vector, then try inserting and querying with 4D vectors.
    store.add_chunks([_make_chunk("c1", "three-d", [1.0, 0.0, 0.0])])

    with pytest.raises(ValueError, match="dimension mismatch"):
        store.add_chunks([_make_chunk("c2", "four-d", [1.0, 0.0, 0.0, 0.0])])

    with pytest.raises(ValueError, match="dimension mismatch"):
        store.query([1.0, 0.0, 0.0, 0.0], top_k=1)
