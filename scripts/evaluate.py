"""Retrieval-only evaluation harness for DocuMind.

Runs retrieval without calling the Gemini LLM (to save API quota), computes
recall@k (k=1..TOP_K), MRR, and not-found accuracy for unanswerable questions,
prints a summary table, writes ``eval/results.md``, and optionally runs a
``--threshold-sweep`` reusing the already-retrieved candidates.
"""

import argparse
from collections.abc import Sequence
import json
import logging
from pathlib import Path
import sys
from typing import Any

# Ensure project root is importable when invoked as `python scripts/evaluate.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.retrieval import embed_query  # noqa: E402
from app.vector_store import DEFAULT_SESSION_ID, VectorStore  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "eval_questions.example.json"
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "eval" / "results.md"
SWEEP_THRESHOLDS: tuple[float, ...] = (
    0.30,
    0.40,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
)


def is_hit(
    chunk: dict[str, Any],
    expected_file: str,
    expected_pages: Sequence[int],
) -> bool:
    """Return True if ``chunk`` matches the expected source filename and page."""
    filename = str(chunk.get("filename") or chunk.get("file") or "")
    page = int(chunk.get("page", -1))
    return filename == expected_file and page in set(expected_pages)


def compute_recall_at_k(
    ranked_chunks: Sequence[dict[str, Any]],
    expected_file: str,
    expected_pages: Sequence[int],
    k: int,
) -> float:
    """Return 1.0 if any of the top-``k`` chunks is a hit, else 0.0."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    top_slice = ranked_chunks[:k]
    return 1.0 if any(is_hit(c, expected_file, expected_pages) for c in top_slice) else 0.0


def compute_reciprocal_rank(
    ranked_chunks: Sequence[dict[str, Any]],
    expected_file: str,
    expected_pages: Sequence[int],
) -> float:
    """Return ``1 / rank`` for the first relevant chunk (1-indexed), or 0.0."""
    for rank, chunk in enumerate(ranked_chunks, start=1):
        if is_hit(chunk, expected_file, expected_pages):
            return 1.0 / rank
    return 0.0


def compute_not_found_accuracy(
    unanswerable_top_scores: Sequence[float],
    threshold: float,
) -> float:
    """Return fraction of unanswerable questions whose best score falls below ``threshold``."""
    if not unanswerable_top_scores:
        return 0.0
    correctly_rejected = sum(1 for score in unanswerable_top_scores if score < threshold)
    return correctly_rejected / len(unanswerable_top_scores)


def summarize_metrics(
    evaluated_items: Sequence[dict[str, Any]],
    top_k: int,
    threshold: float,
) -> dict[str, Any]:
    """Compute recall@1..top_k, MRR, and not-found accuracy from raw retrievals."""
    answerable = [item for item in evaluated_items if item["answerable"]]
    unanswerable = [item for item in evaluated_items if not item["answerable"]]

    recalls: dict[int, float] = {}
    for k in range(1, top_k + 1):
        if answerable:
            hits = [
                compute_recall_at_k(
                    [c for c in item["chunks"] if c["score"] >= threshold],
                    item["expected_file"],
                    item["expected_pages"],
                    k,
                )
                for item in answerable
            ]
            recalls[k] = sum(hits) / len(hits)
        else:
            recalls[k] = 0.0

    if answerable:
        rrs = [
            compute_reciprocal_rank(
                [c for c in item["chunks"] if c["score"] >= threshold],
                item["expected_file"],
                item["expected_pages"],
            )
            for item in answerable
        ]
        mrr = sum(rrs) / len(rrs)
    else:
        mrr = 0.0

    top_scores = [
        float(item["chunks"][0]["score"]) if item["chunks"] else -1.0
        for item in unanswerable
    ]
    not_found_acc = compute_not_found_accuracy(top_scores, threshold)

    return {
        "threshold": threshold,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "recalls": recalls,
        "mrr": mrr,
        "not_found_accuracy": not_found_acc,
    }


def _render_markdown(
    metrics: dict[str, Any],
    top_k: int,
    sweep_rows: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Format evaluation metrics as a clean Markdown report."""
    lines = [
        "# DocuMind Retrieval Evaluation Results",
        "",
        f"- **Answerable questions**: {metrics['answerable_count']}",
        f"- **Unanswerable questions**: {metrics['unanswerable_count']}",
        f"- **TOP_K**: {top_k}",
        f"- **Relevance threshold**: {metrics['threshold']:.2f}",
        "",
        "| Metric | Score |",
        "| --- | ---: |",
    ]
    for k in range(1, top_k + 1):
        lines.append(f"| Recall@{k} | {metrics['recalls'][k]:.3f} |")
    lines.append(f"| MRR | {metrics['mrr']:.3f} |")
    lines.append(f"| Not-Found Accuracy | {metrics['not_found_accuracy']:.3f} |")

    if sweep_rows:
        lines.extend(
            [
                "",
                "## Threshold Sweep",
                "",
                f"| Threshold | Recall@{top_k} (Answerable) | MRR | Not-Found Accuracy |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for row in sweep_rows:
            lines.append(
                f"| {row['threshold']:.2f} | {row['recalls'][top_k]:.3f} | "
                f"{row['mrr']:.3f} | {row['not_found_accuracy']:.3f} |"
            )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the evaluation script."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Evaluate DocuMind retrieval quality without calling the LLM."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to the JSON evaluation question set.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Path to write Markdown evaluation results.",
    )
    parser.add_argument(
        "--session-id",
        default=DEFAULT_SESSION_ID,
        help=f"Session ID containing the ingested evaluation PDFs (default: {DEFAULT_SESSION_ID}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.top_k,
        help=f"Maximum k for recall@k evaluation (default: {settings.top_k}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.relevance_threshold,
        help=f"Relevance threshold for filtering chunks (default: {settings.relevance_threshold}).",
    )
    parser.add_argument(
        "--threshold-sweep",
        action="store_true",
        help="Evaluate not-found accuracy and answerable recall across several thresholds.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run retrieval-only evaluation and write results to Markdown."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    args = parse_args(argv)

    if not args.questions.exists():
        logger.error("Evaluation file not found: %s", args.questions)
        return 1

    dataset: list[dict[str, Any]] = json.loads(
        args.questions.read_text(encoding="utf-8")
    )
    settings = get_settings()
    store = VectorStore(settings.vector_db_path)

    logger.info("Running retrieval-only evaluation on %d question(s)...", len(dataset))
    evaluated_items: list[dict[str, Any]] = []
    for item in dataset:
        question = str(item["question"])
        query_vec = embed_query(question)
        chunks = store.query(
            embedding=query_vec,
            top_k=args.top_k,
            session_id=args.session_id,
        )
        evaluated_items.append(
            {
                "question": question,
                "expected_file": str(item.get("expected_file", "")),
                "expected_pages": list(item.get("expected_pages", [])),
                "answerable": bool(item.get("answerable", True)),
                "chunks": chunks,
            }
        )

    metrics = summarize_metrics(evaluated_items, args.top_k, args.threshold)
    sweep_rows: list[dict[str, Any]] | None = None
    if args.threshold_sweep:
        sweep_rows = [
            summarize_metrics(evaluated_items, args.top_k, t)
            for t in SWEEP_THRESHOLDS
        ]

    markdown = _render_markdown(metrics, args.top_k, sweep_rows=sweep_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")

    # Log the formatted summary table directly to stdout.
    logger.info("\n%s", markdown)
    logger.info("Saved evaluation report to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
