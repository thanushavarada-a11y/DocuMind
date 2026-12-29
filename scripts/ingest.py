"""CLI entrypoint for ingesting PDF documents into the SQLite vector store.

Usage examples:
    python scripts/ingest.py                         # Ingest all PDFs in data/pdfs/
    python scripts/ingest.py data/pdfs/sample.pdf    # Ingest a single PDF file
"""

import argparse
import logging
from pathlib import Path
import sys

# Ensure the project root is importable when run as `python scripts/ingest.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion import (  # noqa: E402
    DEFAULT_SESSION_ID,
    IngestionSummary,
    ingest_directory,
    ingest_pdf,
)

DEFAULT_PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI arguments for PDF ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest PDF files into DocuMind's SQLite + NumPy vector store."
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        type=Path,
        default=None,
        help="Optional path to a single PDF file. Defaults to all PDFs in data/pdfs/.",
    )
    parser.add_argument(
        "--session-id",
        default=DEFAULT_SESSION_ID,
        help=f"Session ID that owns the ingested chunks (default: {DEFAULT_SESSION_ID}).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args(argv)


def configure_logging(level_name: str) -> None:
    """Configure clean structured logging to stdout."""
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def log_summary(summary: IngestionSummary) -> None:
    """Log the final ingestion counts."""
    logger.info(
        "Ingestion complete — files processed: %d | chunks created: %d | "
        "chunks skipped (already present): %d",
        summary.files_processed,
        summary.chunks_created,
        summary.chunks_skipped,
    )


def main(argv: list[str] | None = None) -> int:
    """Run ingestion for either a single PDF or the default data/pdfs directory."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    try:
        if args.pdf_path is not None:
            summary = ingest_pdf(args.pdf_path, session_id=args.session_id)
        else:
            summary = ingest_directory(DEFAULT_PDF_DIR, session_id=args.session_id)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1

    log_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
