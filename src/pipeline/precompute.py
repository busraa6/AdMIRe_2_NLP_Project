"""Precompute LLM outputs (Phases 1-2) and save to TSV for reuse."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.loader import DataItem
from src.models.llm import LLMClient
from src.pipeline.sense import (
    _SENSE_DECISION_PROMPT,
    _SENSE_SCAFFOLD_PROMPT,
    SenseAnalysis,
    normalize_sense_label,
)
from src.pipeline.context import _PARAPHRASE_PROMPT


def precompute_llm_outputs(
    items: list[DataItem], llm: LLMClient, desc: str = "Precomputing"
) -> pd.DataFrame:
    """Run Phases 1-2 on all items and return results as a DataFrame."""
    rows = []
    for item in tqdm(items, desc=desc):
        # Phase 1: Sense classification
        scaffold_prompt = _SENSE_SCAFFOLD_PROMPT.format(
            compound=item.compound, sentence=item.sentence
        )
        scaffold_raw = llm.generate_json(scaffold_prompt, cache_name="sense_scaffold")
        literal_exemplars = scaffold_raw.get("literal_exemplars", [])
        literal_cues = scaffold_raw.get("literal_cues", [])
        figurative_cues = scaffold_raw.get("figurative_cues", [])
        decision_prompt = _SENSE_DECISION_PROMPT.format(
            compound=item.compound,
            sentence=item.sentence,
            literal_exemplars="\n".join(f"- {x}" for x in literal_exemplars) or "-",
            literal_cues="\n".join(f"- {x}" for x in literal_cues) or "-",
            figurative_cues="\n".join(f"- {x}" for x in figurative_cues) or "-",
        )
        decision_raw = llm.generate_json(decision_prompt, cache_name="sense_decision")
        sense = SenseAnalysis(
            sense=normalize_sense_label(decision_raw.get("sense", "idiomatic")),
            literal_exemplars=literal_exemplars,
            literal_cues=literal_cues,
            figurative_cues=figurative_cues,
        )

        # Phase 2: Paraphrase
        if sense.sense == "literal":
            para_prompt = ""
            para_raw_response = ""
            paraphrase = item.compound
        else:
            para_prompt = _PARAPHRASE_PROMPT.format(
                compound=item.compound, sentence=item.sentence
            )
            para_raw = llm.generate_json(para_prompt, cache_name="paraphrase")
            para_raw_response = json.dumps(para_raw)
            paraphrase = para_raw.get("paraphrase", item.compound)

        rows.append({
            "compound": item.compound,
            "sentence": item.sentence,
            # Phase 1 raw
            "sense_prompt": scaffold_prompt,
            "sense_raw_response": json.dumps(scaffold_raw),
            "sense_decision_prompt": decision_prompt,
            "sense_decision_raw_response": json.dumps(decision_raw),
            # Phase 1 parsed
            "sense": sense.sense,
            "literal_exemplars": json.dumps(sense.literal_exemplars),
            "literal_cues": json.dumps(sense.literal_cues),
            "figurative_cues": json.dumps(sense.figurative_cues),
            # Phase 2 raw
            "paraphrase_prompt": para_prompt,
            "paraphrase_raw_response": para_raw_response,
            # Phase 2 parsed
            "paraphrase": paraphrase,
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
