"""Precompute LLM outputs (Phases 1-2) and save to TSV for reuse."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.loader import DataItem
from src.models.llm import LLMClient
from src.pipeline.sense import classify_sense, SenseAnalysis
from src.pipeline.context import generate_context


def precompute_llm_outputs(
    items: list[DataItem], llm: LLMClient, desc: str = "Precomputing"
) -> pd.DataFrame:
    """Run Phases 1-2 on all items and return results as a DataFrame."""
    rows = []
    for item in tqdm(items, desc=desc):
        sense = classify_sense(item.compound, item.sentence, llm)
        context_text = generate_context(item.compound, item.sentence, sense, llm)

        rows.append({
            "compound": item.compound,
            "sentence": item.sentence,
            "sense": sense.sense,
            "literal_exemplars": json.dumps(sense.literal_exemplars),
            "literal_cues": json.dumps(sense.literal_cues),
            "figurative_cues": json.dumps(sense.figurative_cues),
            "paraphrase": context_text,
        })

    return pd.DataFrame(rows)


def save_llm_outputs(df: pd.DataFrame, path: Path) -> None:
    """Save precomputed LLM outputs to TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def load_llm_outputs(path: Path) -> dict[tuple[str, str], dict]:
    """Load precomputed LLM outputs from TSV.

    Returns a dict keyed by (compound, sentence) for fast lookup.
    """
    df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    lookup = {}
    for _, row in df.iterrows():
        key = (row["compound"], row["sentence"])
        lookup[key] = {
            "sense": SenseAnalysis(
                sense=row["sense"],
                literal_exemplars=json.loads(row["literal_exemplars"]),
                literal_cues=json.loads(row["literal_cues"]),
                figurative_cues=json.loads(row["figurative_cues"]),
            ),
            "paraphrase": row["paraphrase"],
        }
    return lookup
