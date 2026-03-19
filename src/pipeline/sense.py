"""Phase 1: Sense classification and cue generation via LLM."""

from __future__ import annotations

from dataclasses import dataclass

from src.models.llm import LLMClient


@dataclass
class SenseAnalysis:
    sense: str  # "idiomatic" or "literal"
    literal_exemplars: list[str]  # 3-4 literal usage examples
    literal_cues: list[str]  # visual cues for literal meaning
    figurative_cues: list[str]  # visual cues for figurative meaning


_SENSE_PROMPT = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Analyze this expression in its context and provide:
1. "sense": Is the expression used "idiomatic" (figuratively) or "literal" (literally) in this sentence?
2. "literal_exemplars": Give 3-4 short phrases showing the LITERAL meaning of "{compound}" (e.g., if the PIE is "cold shoulder", literal exemplars would be about an actual cold shoulder/body part).
3. "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
4. "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Return JSON with keys: sense, literal_exemplars, literal_cues, figurative_cues."""


def classify_sense(
    compound: str, sentence: str, llm: LLMClient
) -> SenseAnalysis:
    """Classify the sense of a PIE in context and generate cues."""
    prompt = _SENSE_PROMPT.format(compound=compound, sentence=sentence)
    result = llm.generate_json(prompt, cache_name="sense_classify")

    return SenseAnalysis(
        sense=result.get("sense", "idiomatic"),
        literal_exemplars=result.get("literal_exemplars", []),
        literal_cues=result.get("literal_cues", []),
        figurative_cues=result.get("figurative_cues", []),
    )
