"""Precompute LLM outputs (Phases 1-2) and save to TSV for reuse."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data.loader import DataItem
from src.models.llm import LLMClient
from src.pipeline.sense import (
    SenseAnalysis,
    get_sense_prompt_schemas,
    normalize_sense_label,
)
from src.pipeline.context import (
    get_context_prompt_schemas,
    _sentence_with_blank,
)


def precompute_llm_outputs(
    items: list[DataItem],
    llm: LLMClient,
    desc: str = "Precomputing",
    paraphrase_mode: str = "two_step",
) -> pd.DataFrame:
    """Run Phases 1-2 on all items and return results as a DataFrame."""
    rows = []
    for item in tqdm(items, desc=desc):
        # Phase 1: Sense classification
        sense_schemas = get_sense_prompt_schemas(item.language, "two_step")
        scaffold_prompt = sense_schemas["advanced_scaffold"].format(compound=item.compound, sentence=item.sentence)
        scaffold_raw = llm.generate_json(scaffold_prompt, cache_name="sense_scaffold")
        literal_exemplars = scaffold_raw.get("literal_exemplars", [])
        literal_cues = scaffold_raw.get("literal_cues", [])
        figurative_cues = scaffold_raw.get("figurative_cues", [])
        decision_prompt = sense_schemas["advanced_decision"].format(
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
        context_schemas = get_context_prompt_schemas(item.language, paraphrase_mode)
        if sense.sense == "literal":
            meaning_prompt = ""
            meaning_raw_response = ""
            meaning = ""
            para_prompt = ""
            para_raw_response = ""
            paraphrase = item.sentence
        elif paraphrase_mode == "single_step":
            meaning_prompt = ""
            meaning_raw_response = ""
            meaning = ""
            para_prompt = context_schemas["single_step"].format(
                compound=item.compound,
                sentence=item.sentence,
            )
            para_raw = llm.generate_json(para_prompt, cache_name="paraphrase_single_step")
            para_raw_response = json.dumps(para_raw)
            paraphrase = para_raw.get("paraphrase", item.sentence)
        else:
            meaning_prompt = context_schemas["meaning"].format(
                blanked_sentence=_sentence_with_blank(item.sentence, item.compound),
            )
            meaning_raw = llm.generate_json(meaning_prompt, cache_name="paraphrase_meaning")
            meaning_raw_response = json.dumps(meaning_raw)
            meaning = str(meaning_raw.get("meaning", "")).strip() or item.compound
            para_prompt = context_schemas["two_step"].format(
                compound=item.compound,
                sentence=item.sentence,
                meaning=meaning,
            )
            para_raw = llm.generate_json(para_prompt, cache_name="paraphrase")
            para_raw_response = json.dumps(para_raw)
            paraphrase = para_raw.get("paraphrase", item.sentence)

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
            "paraphrase_mode": paraphrase_mode,
            "meaning_prompt": meaning_prompt,
            "meaning_raw_response": meaning_raw_response,
            "paraphrase_prompt": para_prompt,
            "paraphrase_raw_response": para_raw_response,
            # Phase 2 parsed
            "meaning": meaning,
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
