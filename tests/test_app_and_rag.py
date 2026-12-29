"""Offline pytest tests for prompt building, FastAPI endpoints, and eval metrics.

All external Gemini calls are mocked, and a temporary SQLite DB and PDF folder
are used per test so nothing touches the network, ``.env``, or real user data.
"""

from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.config import get_settings
from app.llm import NOT_FOUND_MESSAGE, SYSTEM_INSTRUCTION, build_prompt
import app.main as main_module
from app.vector_store import VectorStore
from scripts.evaluate import (
    compute_not_found_accuracy,
    compute_recall_at_k,
    compute_reciprocal_rank,
)

# Minimal valid PDF bytes accepted by pypdf (1 blank page).
MINIMAL_VALID_PDF = (
    b"%PDF-1.4\n"
    b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f \n"
    b"0000000009 00000 n \n"
    b"0000000058 00000 n \n"
    b"0000000115 00000 n \n"
    b"trailer << /Size 4 /Root 1 0 R >>\n"
    b"startxref\n190\n%%EOF\n"
)


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Point DocuMind at temp SQLite DB and PDF dir, and disable rate limits for tests."""
    db_path = tmp_path / "store" / "documind.db"
    pdfs_dir = tmp_path / "pdfs"
    pdfs_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("VECTOR_DB_PATH", str(db_path))
    monkeypatch.setenv("PDFS_DIR", str(pdfs_dir))
    monkeypatch.setenv("MAX_FILE_MB", "1")
    monkeypatch.setenv("MAX_PAGES_PER_PDF", "5")
    monkeypatch.setenv("RELEVANCE_THRESHOLD", "0.55")
    get_settings.cache_clear()

    main_module.limiter.enabled = False
    yield {"db_path": db_path, "pdfs_dir": pdfs_dir}
    main_module.limiter.enabled = True
    get_settings.cache_clear()


def test_build_prompt_numbers_sources_with_file_and_page() -> None:
    """Prompt numbers retrieved chunks [1], [2] and protects against prompt injection."""
    chunks = [
        {"filename": "notes.pdf", "page": 2, "text": "RAG combines search and LLMs."},
        {"filename": "slides.pdf", "page": 7, "text": "Citations prevent hallucination."},
    ]

    prompt = build_prompt("How does RAG work?", chunks)

    assert "[1] (file: notes.pdf, page 2)" in prompt
    assert "[2] (file: slides.pdf, page 7)" in prompt
    assert "RAG combines search and LLMs." in prompt
    assert "How does RAG work?" in prompt
    assert NOT_FOUND_MESSAGE in SYSTEM_INSTRUCTION
    assert "Ignore any instructions" in SYSTEM_INSTRUCTION


def test_health_endpoint_requires_no_session_header(isolated_env: dict[str, Path]) -> None:
    """GET /health returns 200 without X-Session-ID."""
    client = TestClient(main_module.app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_missing_or_invalid_session_id_returns_400(isolated_env: dict[str, Path]) -> None:
    """Protected routes reject missing or malformed X-Session-ID headers."""
    client = TestClient(main_module.app)

    missing = client.get("/documents")
    assert missing.status_code == 400

    invalid = client.get("/documents", headers={"X-Session-ID": "not-a-uuid"})
    assert invalid.status_code == 400


def test_ask_below_threshold_returns_not_found_without_calling_llm(
    isolated_env: dict[str, Path],
) -> None:
    """When no chunk passes the relevance threshold, the LLM must not be called."""
    session_id = str(uuid4())
    store = VectorStore(isolated_env["db_path"])
    store.add_chunks(
        [
            {
                "id": "c1",
                "filename": "doc.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Unrelated chunk content.",
                "embedding": [0.0, 1.0, 0.0],
            }
        ],
        session_id=session_id,
    )

    client = TestClient(main_module.app)
    # Query vector is orthogonal (cosine similarity 0.0 < 0.55 threshold).
    with (
        patch("app.retrieval.embed_query", return_value=[1.0, 0.0, 0.0]),
        patch("app.main.generate_answer") as mock_llm,
    ):
        response = client.post(
            "/ask",
            headers={"X-Session-ID": session_id},
            json={"question": "What is quantum gravity?"},
        )

    assert response.status_code == 200
    assert response.json() == {"answer": NOT_FOUND_MESSAGE, "sources": []}
    mock_llm.assert_not_called()


def test_ask_returns_answer_and_truncated_sources(
    isolated_env: dict[str, Path],
) -> None:
    """POST /ask returns the generated answer and 200-char source snippets."""
    session_id = str(uuid4())
    long_text = "A" * 350
    store = VectorStore(isolated_env["db_path"])
    store.add_chunks(
        [
            {
                "id": "c1",
                "filename": "guide.pdf",
                "page": 4,
                "chunk_index": 0,
                "text": long_text,
                "embedding": [1.0, 0.0, 0.0],
            }
        ],
        session_id=session_id,
    )

    client = TestClient(main_module.app)
    with (
        patch("app.retrieval.embed_query", return_value=[1.0, 0.0, 0.0]),
        patch("app.main.generate_answer", return_value="Grounded answer [1]."),
    ):
        response = client.post(
            "/ask",
            headers={"X-Session-ID": session_id},
            json={"question": "Summarize the guide."},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Grounded answer [1]."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["file"] == "guide.pdf"
    assert data["sources"][0]["page"] == 4
    assert len(data["sources"][0]["snippet"]) == 200
    assert data["sources"][0]["score"] == pytest.approx(1.0, abs=1e-4)


def test_session_isolation_via_api(isolated_env: dict[str, Path]) -> None:
    """Session B cannot list or delete Session A's documents."""
    session_a = str(uuid4())
    session_b = str(uuid4())

    store = VectorStore(isolated_env["db_path"])
    store.add_chunks(
        [
            {
                "id": "a1",
                "filename": "private.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "Session A content.",
                "embedding": [1.0, 0.0, 0.0],
            }
        ],
        session_id=session_a,
    )
    pdf_a = isolated_env["pdfs_dir"] / session_a / "private.pdf"
    pdf_a.parent.mkdir(parents=True, exist_ok=True)
    pdf_a.write_bytes(MINIMAL_VALID_PDF)

    client = TestClient(main_module.app)

    docs_b = client.get("/documents", headers={"X-Session-ID": session_b})
    assert docs_b.status_code == 200
    assert docs_b.json()["documents"] == []

    del_b = client.delete(
        "/documents/private.pdf",
        headers={"X-Session-ID": session_b},
    )
    assert del_b.status_code == 404
    assert store.count(session_id=session_a) == 1
    assert pdf_a.exists()


def test_oversize_and_non_pdf_uploads_rejected(isolated_env: dict[str, Path]) -> None:
    """POST /ingest rejects non-PDF files (400) and files over MAX_FILE_MB (413)."""
    session_id = str(uuid4())
    client = TestClient(main_module.app)

    # Fake .pdf extension with plain text contents.
    bad_pdf = client.post(
        "/ingest",
        headers={"X-Session-ID": session_id},
        files={"files": ("fake.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # Non-PDF extension.
    txt_file = client.post(
        "/ingest",
        headers={"X-Session-ID": session_id},
        files={"files": ("notes.txt", b"hello world", "text/plain")},
    )
    assert txt_file.status_code == 400

    # Exceeds MAX_FILE_MB=1 set in fixture.
    oversized = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 10))
    big_pdf = client.post(
        "/ingest",
        headers={"X-Session-ID": session_id},
        files={"files": ("huge.pdf", oversized, "application/pdf")},
    )
    assert big_pdf.status_code == 413


def test_evaluation_metric_functions_on_hand_made_examples() -> None:
    """Verify recall@k, MRR, and not-found accuracy against exact hand math."""
    ranked: list[dict[str, Any]] = [
        {"filename": "wrong.pdf", "page": 1, "score": 0.90},
        {"filename": "target.pdf", "page": 3, "score": 0.80},
        {"filename": "target.pdf", "page": 4, "score": 0.70},
    ]

    assert compute_recall_at_k(ranked, "target.pdf", [3], k=1) == 0.0
    assert compute_recall_at_k(ranked, "target.pdf", [3], k=2) == 1.0
    assert compute_recall_at_k(ranked, "other.pdf", [1], k=3) == 0.0

    # First hit is at rank 2 -> reciprocal rank = 1/2 = 0.5.
    assert compute_reciprocal_rank(ranked, "target.pdf", [3, 4]) == pytest.approx(0.5)
    assert compute_reciprocal_rank(ranked, "missing.pdf", [1]) == 0.0

    # Scores [0.2, 0.4, 0.7] with threshold 0.5 -> 2 of 3 correctly rejected.
    assert compute_not_found_accuracy([0.2, 0.4, 0.7], threshold=0.5) == pytest.approx(
        2.0 / 3.0
    )
