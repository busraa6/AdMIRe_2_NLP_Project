"""Run `main.py submit` across all interesting ablations and dump per-config dirs.

Assumes Phase 1+2 outputs are precomputed in --precomputed-dir (default
llm_outputs/test/), produced by scripts/precompute_test_languages.py.

Usage:
    python scripts/submit_all_ablations.py
    python scripts/submit_all_ablations.py --output-root submissions
    python scripts/submit_all_ablations.py --ablations baseline,axis_distractor,full
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_ABLATIONS = [
    "baseline",
    "baseline_mix",
    "baseline_paraphrase",
    "axis_only",
    "axis_distractor",
    "axis_distractor_residual",
    "full",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablations", default=",".join(DEFAULT_ABLATIONS),
                        help="Comma-separated ablation names (must exist in ABLATION_CONFIGS)")
    parser.add_argument("--output-root", default="submissions",
                        help="Root directory; each ablation gets its own subfolder")
    parser.add_argument("--precomputed-dir", default="llm_outputs/test",
                        help="Directory containing per-language Phase 1+2 TSVs")
    args = parser.parse_args()

    ablations = [a.strip() for a in args.ablations.split(",") if a.strip()]
    out_root = REPO_ROOT / args.output_root
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Running {len(ablations)} ablations: {ablations}")
    print(f"Output root:        {out_root}")
    print(f"Precomputed Phase 1+2 dir: {args.precomputed_dir}\n")

    for ablation in ablations:
        out_dir = out_root / ablation
        print("=" * 60)
        print(f"=== submit: {ablation}  →  {out_dir}")
        print("=" * 60)
        cmd = [
            sys.executable, "main.py", "submit",
            "--ablation", ablation,
            "--output-dir", str(out_dir),
            "--precomputed-dir", args.precomputed_dir,
        ]
        result = subprocess.run(cmd, cwd=REPO_ROOT)
        if result.returncode != 0:
            print(f"[fail] {ablation} returned exit code {result.returncode}; continuing")

    print("\nAll ablations submitted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
