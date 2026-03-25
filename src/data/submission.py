"""Write predicted rankings to submission TSV format."""

from __future__ import annotations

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
