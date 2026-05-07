"""Precompute Phase 1+2 LLM outputs and dump to a human-readable TSV.

Why this exists:
    The SQLite cache (`.llm_cache.db`) already memoizes every LLM call by
    prompt hash, so re-running the pipeline is free after the first pass.
    The TSV produced here is purely for *human inspection* and for sharing a
    portable, reviewable record of what the LLM produced — not as the primary
    cache layer.

Design:
    Calls the canonical pipeline functions (`classify_sense`,
    `classify_sense_single_step`, `generate_context`) with a `trace` dict so
    we capture every prompt + parsed response without duplicating prompt
    construction. If those functions change, this module follows automatically.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.loader import DataItem
from src.models.llm import LLMClient
from src.pipeline.context import generate_context
from src.pipeline.sense import (
    SenseAnalysis,
    classify_sense,
    classify_sense_single_step,
)


def _dumps(obj) -> str:
    """JSON-dump a Python object as a compact TSV-safe string."""
    return json.dumps(obj, ensure_ascii=False)


def precompute_llm_outputs(
    items: list[DataItem],
    llm: LLMClient,
    desc: str = "Precomputing",
    paraphrase_mode: str = "two_step",
    sense_mode: str = "two_step",
) -> pd.DataFrame:
    """Run Phases 1-2 on all items and collect results into a DataFrame."""
    rows = []
    for item in tqdm(items, desc=desc):
        sense_trace: dict = {}
        if sense_mode == "single_step":
            sense = classify_sense_single_step(
                item.compound, item.sentence, llm, item.language, trace=sense_trace,
            )
        else:
            sense = classify_sense(
                item.compound, item.sentence, llm, item.language, trace=sense_trace,
            )

        ctx_trace: dict = {}
        paraphrase = generate_context(
            item.compound, item.sentence, sense, llm,
            paraphrase_mode, item.language, trace=ctx_trace,
        )

        rows.append({
            "compound": item.compound,
            "sentence": item.sentence,
            "sense_mode": sense_mode,
            "paraphrase_mode": paraphrase_mode,
            # Phase 1 parsed
            "sense": sense.sense,
            "literal_exemplars": _dumps(sense.literal_exemplars),
            "literal_cues": _dumps(sense.literal_cues),
            "figurative_cues": _dumps(sense.figurative_cues),
            # Phase 2 parsed
            "paraphrase": paraphrase,
            # Traces (raw prompts + parsed responses for inspection)
            "sense_trace": _dumps(sense_trace),
            "context_trace": _dumps(ctx_trace),
        })

    return pd.DataFrame(rows)


def save_llm_outputs(df: pd.DataFrame, path: Path) -> None:
    """Save precomputed LLM outputs to TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def load_llm_outputs(path: Path) -> dict[tuple[str, str], dict]:
    """Load precomputed LLM outputs into a dict keyed by (compound, sentence)."""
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
