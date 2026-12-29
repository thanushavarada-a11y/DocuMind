"""Lightweight local vector store backed by SQLite and NumPy.

Replaces ChromaDB so DocuMind runs with zero gRPC or native vector-DB DLLs.
All chunks and L2-normalized ``float32`` embeddings live inside a single
SQLite file (WAL mode), and similarity search uses exact cosine similarity
computed as a plain NumPy dot product over the matching session rows.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Default session name used for single-user local CLI ingestion and testing.
DEFAULT_SESSION_ID: str = "local-dev"

# Keep SQLite IN (...) queries well below SQLite's bound-parameter limit.
ID_LOOKUP_BATCH_SIZE: int = 500


def _normalize_embedding(
    embedding: Sequence[float] | np.ndarray,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validate and L2-normalize a 1D embedding vector to ``float32``.

    Storing unit-length vectors makes cosine similarity equal to a simple
    dot product at query time.
    """
    vec = np.asarray(embedding, dtype=np.float32)

    if vec.ndim != 1 or vec.size == 0:
        raise ValueError(
            f"Embedding must be a non-empty 1D vector, got shape {vec.shape}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError("Embedding contains NaN or infinite values.")
    if expected_dim is not None and vec.shape[0] != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {vec.shape[0]}."
        )

    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("Embedding vector must have non-zero norm.")

    return (vec / norm).astype(np.float32, copy=False)


class VectorStore:
    """SQLite + NumPy vector store with per-session isolation.

    Every read and write operation requires a ``session_id`` (defaulting to
    ``"local-dev"``) and strictly scopes SQL queries to that session.
    """

    def __init__(self, db_path: Path | str) -> None:
        """Open (or create) the SQLite database file and ensure schema exists."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection configured with WAL mode and auto-commit."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create the ``chunks`` table and lookup index if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_session_filename
                ON chunks (session_id, filename)
                """
            )

    @staticmethod
    def _get_stored_dimension(conn: sqlite3.Connection) -> int | None:
        """Return the embedding vector length stored in the DB, or ``None`` if empty."""
        row = conn.execute("SELECT length(embedding) AS byte_len FROM chunks LIMIT 1").fetchone()
        if row is None:
            return None
        byte_len = int(row["byte_len"])
        if byte_len % 4 != 0:
            raise ValueError(f"Corrupted embedding BLOB length: {byte_len} bytes.")
        return byte_len // 4

    def existing_ids(
        self,
        ids: Sequence[str],
        session_id: str = DEFAULT_SESSION_ID,
    ) -> set[str]:
        """Return the subset of ``ids`` already stored for ``session_id``."""
        if not ids:
            return set()

        found: set[str] = set()
        with self._connect() as conn:
            for start in range(0, len(ids), ID_LOOKUP_BATCH_SIZE):
                batch = list(ids[start : start + ID_LOOKUP_BATCH_SIZE])
                placeholders = ", ".join("?" for _ in batch)
                sql = (
                    "SELECT id FROM chunks "
                    f"WHERE session_id = ? AND id IN ({placeholders})"
                )
                rows = conn.execute(sql, [session_id, *batch]).fetchall()
                found.update(str(row["id"]) for row in rows)

        return found

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        session_id: str = DEFAULT_SESSION_ID,
    ) -> int:
        """Insert chunk rows using ``INSERT OR IGNORE`` and return new row count.

        Each item in ``chunks`` must contain keys: ``id``, ``filename``,
        ``page``, ``chunk_index``, ``text``, and ``embedding``.
        """
        if not chunks:
            return 0

        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            # Validate every embedding against the DB's existing dimension
            # (or the first vector in this batch) before inserting anything.
            expected_dim = self._get_stored_dimension(conn)
            rows_to_insert: list[tuple[str, str, str, int, int, str, bytes, str]] = []

            for chunk in chunks:
                normalized = _normalize_embedding(
                    chunk["embedding"],
                    expected_dim=expected_dim,
                )
                if expected_dim is None:
                    expected_dim = int(normalized.shape[0])

                rows_to_insert.append(
                    (
                        str(chunk["id"]),
                        session_id,
                        str(chunk["filename"]),
                        int(chunk["page"]),
                        int(chunk["chunk_index"]),
                        str(chunk["text"]),
                        normalized.tobytes(),
                        created_at,
                    )
                )

            changes_before = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO chunks (
                    id, session_id, filename, page, chunk_index,
                    text, embedding, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            inserted_count = conn.total_changes - changes_before

        logger.debug(
            "Inserted %d/%d chunk(s) into session '%s'",
            inserted_count,
            len(chunks),
            session_id,
        )
        return inserted_count

    def query(
        self,
        embedding: Sequence[float] | np.ndarray,
        top_k: int,
        session_id: str = DEFAULT_SESSION_ID,
        filenames: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the ``top_k`` closest chunks using exact cosine similarity.

        Only rows matching ``session_id`` (and ``filenames``, when provided)
        are loaded and scored with NumPy.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}.")

        query_vec = _normalize_embedding(embedding)

        # An explicit empty filename filter matches zero documents.
        filename_list: list[str] | None = None
        if filenames is not None:
            filename_list = [str(name) for name in filenames]
            if not filename_list:
                return []

        with self._connect() as conn:
            stored_dim = self._get_stored_dimension(conn)
            if stored_dim is not None and query_vec.shape[0] != stored_dim:
                raise ValueError(
                    f"Query embedding dimension mismatch: expected {stored_dim}, "
                    f"got {query_vec.shape[0]}."
                )

            if filename_list is not None:
                placeholders = ", ".join("?" for _ in filename_list)
                sql = (
                    "SELECT filename, page, chunk_index, text, embedding "
                    f"FROM chunks WHERE session_id = ? AND filename IN ({placeholders})"
                )
                params: list[Any] = [session_id, *filename_list]
            else:
                sql = (
                    "SELECT filename, page, chunk_index, text, embedding "
                    "FROM chunks WHERE session_id = ?"
                )
                params = [session_id]

            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        # Stack unit-length float32 vectors into (N, D) so dot product = cosine similarity.
        matrix = np.vstack(
            [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        )
        scores = matrix @ query_vec

        limit = min(top_k, len(rows))
        top_indices = np.argsort(scores)[::-1][:limit]

        return [
            {
                "text": str(rows[int(idx)]["text"]),
                "filename": str(rows[int(idx)]["filename"]),
                "page": int(rows[int(idx)]["page"]),
                "chunk_index": int(rows[int(idx)]["chunk_index"]),
                "score": float(scores[int(idx)]),
            }
            for idx in top_indices
        ]

    def list_documents(
        self,
        session_id: str = DEFAULT_SESSION_ID,
    ) -> list[dict[str, Any]]:
        """Return filenames and chunk counts stored for ``session_id``."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT filename, COUNT(*) AS chunk_count
                FROM chunks
                WHERE session_id = ?
                GROUP BY filename
                ORDER BY filename ASC
                """,
                (session_id,),
            ).fetchall()

        return [
            {
                "filename": str(row["filename"]),
                "chunk_count": int(row["chunk_count"]),
            }
            for row in rows
        ]

    def delete_document(
        self,
        session_id: str = DEFAULT_SESSION_ID,
        filename: str = "",
    ) -> int:
        """Delete all chunks for ``filename`` inside ``session_id``."""
        if not filename:
            raise ValueError("filename must be a non-empty string.")

        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM chunks WHERE session_id = ? AND filename = ?",
                (session_id, filename),
            )
            deleted_count = int(cursor.rowcount)

        logger.debug(
            "Deleted %d chunk(s) for '%s' in session '%s'",
            deleted_count,
            filename,
            session_id,
        )
        return deleted_count

    def count(self, session_id: str = DEFAULT_SESSION_ID) -> int:
        """Return the number of chunks stored for ``session_id``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total FROM chunks WHERE session_id = ?",
                (session_id,),
            ).fetchone()

        return int(row["total"]) if row is not None else 0

    def delete_older_than(self, max_age_hours: int) -> int:
        """Delete chunks created more than ``max_age_hours`` ago across all sessions."""
        if max_age_hours <= 0:
            raise ValueError(f"max_age_hours must be positive, got {max_age_hours}.")

        cutoff_iso = (
            datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
        ).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM chunks WHERE created_at < ?",
                (cutoff_iso,),
            )
            deleted_count = int(cursor.rowcount)

        logger.info(
            "Purged %d expired chunk(s) older than %d hour(s).",
            deleted_count,
            max_age_hours,
        )
        return deleted_count
