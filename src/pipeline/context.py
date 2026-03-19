"""Phase 2: Contextual representation (paraphrase generation)."""

from __future__ import annotations

from src.models.llm import LLMClient
from src.pipeline.sense import SenseAnalysis


_PARAPHRASE_PROMPT = """You are an expert linguist. The expression "{compound}" is used IDIOMATICALLY (figuratively) in this sentence:

"{sentence}"

Rewrite the sentence replacing the idiomatic expression with a literal, non-figurative description of its meaning. Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence."""


def generate_context(
    compound: str,
    sentence: str,
    sense: SenseAnalysis,
    llm: LLMClient,
) -> str:
    """Generate contextual text representation.

    If idiomatic: generate a non-figurative paraphrase.
    If literal: return the original PIE.
    """
    if sense.sense == "literal":
        return compound

    prompt = _PARAPHRASE_PROMPT.format(compound=compound, sentence=sentence)
    result = llm.generate_json(prompt, cache_name="paraphrase")
    return result.get("paraphrase", compound)
