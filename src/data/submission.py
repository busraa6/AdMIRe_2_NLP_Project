"""Write predicted rankings to submission TSV format."""

from __future__ import annotations

import csv
from pathlib import Path

from src.data.loader import DataItem


def write_submission(
    items: list[DataItem],
    predictions: list[list[str]],
    output_path: Path,
) -> None:
    """Write a submission TSV with predicted rankings.

    The output matches the test TSV format with populated expected_order.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    # Header
    header_parts = ["compound", "sentence", "expected_order"]
    for i in range(1, 6):
        header_parts.extend([f"image{i}_name", f"image{i}_caption"])
    lines.append("\t".join(header_parts))

    for item, pred in zip(items, predictions):
        parts = [
            item.compound,
            item.sentence,
            str(pred),
        ]
        for c in item.candidates:
            parts.extend([c.name, c.caption])
        lines.append("\t".join(parts))

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_baseline_scores(
    rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Write candidate-level baseline scores to a TSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "compound",
        "sentence",
        "language",
        "split",
        "sentence_type",
        "query_mode",
        "alpha",
        "candidate_name",
        "candidate_caption",
        "score",
        "pred_rank",
        "is_top1",
        "gold_rank",
        "gold_relevance",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
