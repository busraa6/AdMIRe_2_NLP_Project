"""Precompute Phase 1+2 LLM outputs for all 15 zero-shot test languages.

Reads the language list from data/test/ on disk, so you don't have to maintain
it. Skips any language whose TSV already exists. Resumable.

Usage:
    python scripts/precompute_test_languages.py
    python scripts/precompute_test_languages.py --output-dir llm_outputs/test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def discover_test_languages(data_root: Path = REPO_ROOT / "data" / "test") -> list[str]:
    """Test languages = subfolders of data/test/ except admire_file."""
    return sorted(
        d.name for d in data_root.iterdir()
        if d.is_dir() and d.name != "admire_file"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="llm_outputs/test",
                        help="Where to write per-language TSVs")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite even if a TSV already exists")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    langs = discover_test_languages()
    print(f"Found {len(langs)} test languages: {langs}\n")

    for lang in langs:
        out_path = out_dir / f"{lang}.tsv"
        if out_path.exists() and not args.force:
            print(f"[skip] {lang}  ({out_path} already exists)")
            continue
        print(f"\n=== precompute {lang} ===")
        cmd = [
            sys.executable, "main.py", "precompute",
            "--language", lang,
            "--split", "test",
            "--output", str(out_path),
        ]
        result = subprocess.run(cmd, cwd=REPO_ROOT)
        if result.returncode != 0:
            print(f"[fail] {lang} returned exit code {result.returncode}; continuing")

    print("\nAll languages processed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
