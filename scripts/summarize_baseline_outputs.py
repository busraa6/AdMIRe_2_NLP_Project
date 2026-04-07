"""Summarize baseline score TSVs into CSV and Markdown tables."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import evaluate_predictions


FILE_RE = re.compile(
    r"^baseline_(?P<language>[a-z]+)_(?P<split>[a-z]+)_(?P<query_mode>sentence|compound)_a(?P<alpha>0|05|1)\.tsv$"
)


def _alpha_label(raw: str) -> str:
    return {"0": "0", "05": "0.5", "1": "1"}.get(raw, raw)


def _alpha_sort_value(alpha: str) -> float:
    return float(alpha)


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def _load_run(path: Path) -> dict[str, object]:
    match = FILE_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected baseline output filename: {path.name}")

    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = (
                row["language"],
                row["split"],
                row["compound"],
                row["sentence"],
            )
            grouped[key].append(row)

    predictions: list[list[str]] = []
    golds: list[list[str]] = []
    literal_predictions: list[list[str]] = []
    literal_golds: list[list[str]] = []
    idiomatic_predictions: list[list[str]] = []
    idiomatic_golds: list[list[str]] = []

    for rows in grouped.values():
        rows_by_pred = sorted(rows, key=lambda row: int(row["pred_rank"]))
        prediction = [row["candidate_name"] for row in rows_by_pred]

        gold_rows = [row for row in rows if row["gold_rank"]]
        if not gold_rows:
            continue

        rows_by_gold = sorted(gold_rows, key=lambda row: int(row["gold_rank"]))
        gold = [row["candidate_name"] for row in rows_by_gold]
        sentence_type = rows[0]["sentence_type"]

        predictions.append(prediction)
        golds.append(gold)

        if sentence_type == "literal":
            literal_predictions.append(prediction)
            literal_golds.append(gold)
        elif sentence_type == "idiomatic":
            idiomatic_predictions.append(prediction)
            idiomatic_golds.append(gold)

    overall = evaluate_predictions(predictions, golds)
    literal = evaluate_predictions(literal_predictions, literal_golds)
    idiomatic = evaluate_predictions(idiomatic_predictions, idiomatic_golds)

    return {
        "language": match.group("language").upper(),
        "split": match.group("split"),
        "query_mode": match.group("query_mode"),
        "alpha": _alpha_label(match.group("alpha")),
        "overall_ndcg": overall["ndcg_at_5"],
        "overall_top1": overall["top1_accuracy"],
        "overall_items": int(overall["n_items"]),
        "literal_ndcg": literal["ndcg_at_5"],
        "literal_top1": literal["top1_accuracy"],
        "literal_items": int(literal["n_items"]),
        "idiomatic_ndcg": idiomatic["ndcg_at_5"],
        "idiomatic_top1": idiomatic["top1_accuracy"],
        "idiomatic_items": int(idiomatic["n_items"]),
        "path": str(path),
    }


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "language",
        "split",
        "query_mode",
        "alpha",
        "overall_ndcg",
        "overall_top1",
        "overall_items",
        "literal_ndcg",
        "literal_top1",
        "literal_items",
        "idiomatic_ndcg",
        "idiomatic_top1",
        "idiomatic_items",
        "path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown_table(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Language | Split | Query | Alpha | Overall nDCG@5 | Overall Top-1 | Literal nDCG@5 | Literal Top-1 | Idiomatic nDCG@5 | Idiomatic Top-1 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {language} | {split} | {query_mode} | {alpha} | {overall_ndcg} | {overall_top1} | {literal_ndcg} | {literal_top1} | {idiomatic_ndcg} | {idiomatic_top1} |".format(
                language=row["language"],
                split=row["split"],
                query_mode=row["query_mode"],
                alpha=row["alpha"],
                overall_ndcg=_format_metric(float(row["overall_ndcg"])),
                overall_top1=_format_metric(float(row["overall_top1"])),
                literal_ndcg=_format_metric(float(row["literal_ndcg"])),
                literal_top1=_format_metric(float(row["literal_top1"])),
                idiomatic_ndcg=_format_metric(float(row["idiomatic_ndcg"])),
                idiomatic_top1=_format_metric(float(row["idiomatic_top1"])),
            )
        )
    return "\n".join(lines) + "\n"


def _report_markdown(rows: list[dict[str, object]]) -> str:
    split_values = sorted({str(row["split"]) for row in rows})
    language_values = sorted({str(row["language"]) for row in rows})
    query_values = sorted({str(row["query_mode"]) for row in rows})
    alpha_values = sorted({str(row["alpha"]) for row in rows}, key=_alpha_sort_value)

    split_text = ", ".join(f"`{value}`" for value in split_values)
    language_text = ", ".join(language_values)
    query_text = ", ".join(f"`{value}`" for value in query_values)
    alpha_text = ", ".join(alpha_values)

    intro = (
        "## Baseline Results\n\n"
        f"The table below summarizes baseline performance on split(s) {split_text} for {language_text} "
        f"across query modes ({query_text}) and fusion weights (`alpha = {alpha_text}`).\n\n"
    )
    return intro + _markdown_table(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize baseline score TSV files.")
    parser.add_argument("--input-dir", default="outputs", help="Directory containing baseline score TSVs")
    parser.add_argument("--csv-out", default="outputs/baseline_summary.csv", help="Output CSV path")
    parser.add_argument("--md-out", default="outputs/baseline_summary.md", help="Output Markdown path")
    parser.add_argument(
        "--report-md-out",
        default="outputs/report_baseline_table.md",
        help="Output Markdown path for report-ready table",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob("baseline_*.tsv"))
    if not files:
        raise SystemExit(f"No baseline TSVs found in {input_dir}")

    rows = [_load_run(path) for path in files]
    rows.sort(key=lambda row: (row["language"], row["split"], row["query_mode"], _alpha_sort_value(str(row["alpha"]))))

    csv_out = Path(args.csv_out)
    md_out = Path(args.md_out)
    report_md_out = Path(args.report_md_out)
    _write_csv(rows, csv_out)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(_markdown_table(rows), encoding="utf-8")
    report_md_out.parent.mkdir(parents=True, exist_ok=True)
    report_md_out.write_text(_report_markdown(rows), encoding="utf-8")

    print(f"Wrote {csv_out}")
    print(f"Wrote {md_out}")
    print(f"Wrote {report_md_out}")
    print()
    print(_markdown_table(rows))


if __name__ == "__main__":
    main()
