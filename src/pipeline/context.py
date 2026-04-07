"""Phase 2: Contextual representation (paraphrase generation)."""

from __future__ import annotations

from src.models.llm import LLMClient
from src.pipeline.sense import SenseAnalysis


def _sentence_with_blank(sentence: str, compound: str) -> str:
    """Replace the first occurrence of the compound with a blank."""
    if compound in sentence:
        return sentence.replace(compound, "_____", 1)
    return sentence


_MEANING_PROMPT = """You are an expert linguist.

Fill in the blank with a short, literal, non-figurative phrase that best completes the sentence.

"{blanked_sentence}"

Return JSON with key "meaning" containing only the short phrase that fills the blank, not the full sentence."""


_SINGLE_STEP_PARAPHRASE_PROMPT = """You are an expert linguist.

"{sentence}"

Rewrite the full sentence by replacing the expression "{compound}" with a literal, non-figurative description of its meaning in context. Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence."""


_PARAPHRASE_PROMPT = """You are an expert linguist.

"{sentence}"

Use this meaning of the expression:
{compound} = {meaning}

Rewrite the full sentence by replacing the expression "{compound}" with that literal, non-figurative meaning. Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence."""


def generate_context(
    compound: str,
    sentence: str,
    sense: SenseAnalysis,
    llm: LLMClient,
    paraphrase_mode: str = "two_step",
) -> str:
    """Generate contextual text representation.

    If idiomatic: generate a non-figurative paraphrase.
    If literal: keep the original sentence.
    """
    if sense.sense == "literal":
        return sentence

    if paraphrase_mode == "single_step":
        paraphrase_prompt = _SINGLE_STEP_PARAPHRASE_PROMPT.format(
            compound=compound,
            sentence=sentence,
        )
        result = llm.generate_json(paraphrase_prompt, cache_name="paraphrase_single_step")
        return result.get("paraphrase", sentence)

    meaning_prompt = _MEANING_PROMPT.format(
        blanked_sentence=_sentence_with_blank(sentence, compound),
    )
    meaning_result = llm.generate_json(meaning_prompt, cache_name="paraphrase_meaning")
    meaning = str(meaning_result.get("meaning", "")).strip() or compound

    paraphrase_prompt = _PARAPHRASE_PROMPT.format(
        compound=compound,
        sentence=sentence,
        meaning=meaning,
    )
    result = llm.generate_json(paraphrase_prompt, cache_name="paraphrase")
    return result.get("paraphrase", sentence)
