"""Print PT items where the predicted sense disagrees with gold.

Usage:
    uv run python scripts/diagnose_pt_sense.py llm_outputs/tune.tsv

Shows compound, sentence, gold vs pred, plus the LLM-generated cues and
paraphrase so you can spot prompt failures vs genuine ambiguity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# Make `src` importable when running from the repo root or scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DataConfig
from src.data.loader import load_pool


def main(tsv_path: str, pool: str = "tune") -> None:
    df = pd.read_csv(tsv_path, sep="\t", dtype=str).fillna("")
    pred_by_key = {(r["compound"], r["sentence"]): r for _, r in df.iterrows()}

    items = load_pool(pool, DataConfig())
    pt_items = [it for it in items if it.language == "PT" and it.sentence_type in {"idiomatic", "literal"}]

    mismatches = []
    for it in pt_items:
        row = pred_by_key.get((it.compound, it.sentence))
        if row is None:
            continue
        if row["sense"] != it.sentence_type:
            mismatches.append((it, row))

    print(f"PT items in pool '{pool}': {len(pt_items)}")
    print(f"Mismatches: {len(mismatches)}\n")

    for it, row in mismatches:
        print("=" * 80)
        print(f"compound:   {it.compound}")
        print(f"sentence:   {it.sentence}")
        print(f"gold:       {it.sentence_type}")
        print(f"predicted:  {row['sense']}")
        print(f"paraphrase: {row['paraphrase'][:160]}")
        try:
            lit_ex = json.loads(row["literal_exemplars"])
            lit_cu = json.loads(row["literal_cues"])
            fig_cu = json.loads(row["figurative_cues"])
            print(f"lit_exemplars: {lit_ex}")
            print(f"lit_cues:      {lit_cu}")
            print(f"fig_cues:      {fig_cu}")
        except Exception as e:
            print(f"(couldn't parse cues: {e})")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "tune")
