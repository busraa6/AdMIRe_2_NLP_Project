"""Rename per-language submission TSVs to two-letter ISO codes and pack flat zips.

CodaBench expects files named submission_<ISO>.tsv (e.g. submission_ZH.tsv,
submission_PT-BR.tsv) with no subdirectories inside the zip. Our pipeline
writes submission_<FullName>.tsv (e.g. submission_Chinese.tsv) under
submissions/<ablation>/, so this script translates and packages them.

Usage:
    python scripts/build_codabench_zips.py
    python scripts/build_codabench_zips.py --ablations full,axis_distractor
    python scripts/build_codabench_zips.py --submissions-root submissions \
        --output-root submission_zips_codabench
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CODE_MAP = {
    "Chinese": "ZH",
    "Georgian": "KA",
    "Greek": "EL",
    "Igbo": "IG",
    "Kazakh": "KK",
    "Norwegian": "NO",
    "Portuguese-Brazil": "PT-BR",
    "Portuguese-Portugal": "PT-PT",
    "Russian": "RU",
    "Serbian": "SR",
    "Slovak": "SK",
    "Slovenian": "SL",
    "Spanish-Ecuador": "ES-EC",
    "Turkish": "TR",
    "Uzbek": "UZ",
}


def build_zip(src_dir: Path, out_zip: Path) -> int:
    """Write a flat zip of submission_<Lang>.tsv → submission_<ISO>.tsv. Returns count."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for tsv in sorted(src_dir.glob("submission_*.tsv")):
            full_name = tsv.stem.replace("submission_", "")
            iso = CODE_MAP.get(full_name)
            if iso is None:
                print(f"  [warn] unknown language '{full_name}' in {tsv}; skipping")
                continue
            zf.write(tsv, arcname=f"submission_{iso}.tsv")
            n += 1
    return n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--submissions-root", default="submissions",
        help="Root containing per-ablation subdirs (e.g. submissions/full/).",
    )
    parser.add_argument(
        "--output-root", default="submission_zips",
        help="Where to write the codabench-ready zips.",
    )
    parser.add_argument(
        "--ablations",
        help="Comma-separated ablation names; defaults to every subdir found.",
    )
    args = parser.parse_args()

    sub_root = REPO_ROOT / args.submissions_root
    out_root = REPO_ROOT / args.output_root

    if args.ablations:
        ablations = [a.strip() for a in args.ablations.split(",") if a.strip()]
    else:
        ablations = sorted(p.name for p in sub_root.iterdir() if p.is_dir())

    if not ablations:
        print(f"No ablation subdirectories found under {sub_root}")
        return 1

    out_root.mkdir(parents=True, exist_ok=True)
    print(f"Packing {len(ablations)} ablation(s) → {out_root}\n")

    for ab in ablations:
        src = sub_root / ab
        if not src.is_dir():
            print(f"  [skip] {ab}: directory missing at {src}")
            continue
        out_zip = out_root / f"submissions_{ab}_codabench.zip"
        n = build_zip(src, out_zip)
        print(f"  {ab:32}  {n:>2} files  →  {out_zip.relative_to(REPO_ROOT)}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
