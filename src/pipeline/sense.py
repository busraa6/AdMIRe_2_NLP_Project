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


_SENSE_SCAFFOLD_PROMPT = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Before deciding whether the usage is literal or idiomatic, first analyze both interpretations.

Return JSON with keys:
- "literal_exemplars": 3-4 short phrases showing the LITERAL meaning of "{compound}".
- "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
- "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Do not decide the final sense yet."""


_SENSE_DECISION_PROMPT = """You are an expert linguist deciding whether a potentially idiomatic expression is literal or idiomatic in context.

Expression: "{compound}"
Context sentence: "{sentence}"

Literal exemplars:
{literal_exemplars}

Literal visual cues:
{literal_cues}

Figurative visual cues:
{figurative_cues}

Now decide the final label.

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}"""


_SENSE_SINGLE_STEP_PROMPT = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Analyze this expression in its context and provide:
1. "sense": Is the expression used "idiomatic" (figuratively) or "literal" (literally) in this sentence?
2. "literal_exemplars": Give 3-4 short phrases showing the LITERAL meaning of "{compound}".
3. "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
4. "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Return JSON with keys: sense, literal_exemplars, literal_cues, figurative_cues."""


_BASELINE_SENSE_PROMPT = """You are an expert linguist classifying a potentially idiomatic expression in context.

Expression: "{compound}"
Context sentence: "{sentence}"

Is the expression used idiomatically or literally in this sentence?

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}"""


def normalize_sense_label(value: str | None) -> str:
    """Normalize model output to one of: idiomatic, literal."""
    text = (value or "").strip().lower()
    if "literal" in text:
        return "literal"
    if "idiom" in text or "figur" in text:
        return "idiomatic"
    return "idiomatic"


def classify_sense(
    compound: str, sentence: str, llm: LLMClient
) -> SenseAnalysis:
    """Two-stage sense classification with literal-first scaffolding."""
    scaffold_prompt = _SENSE_SCAFFOLD_PROMPT.format(
        compound=compound,
        sentence=sentence,
    )
    scaffold = llm.generate_json(scaffold_prompt, cache_name="sense_scaffold")

    literal_exemplars = scaffold.get("literal_exemplars", [])
    literal_cues = scaffold.get("literal_cues", [])
    figurative_cues = scaffold.get("figurative_cues", [])

    decision_prompt = _SENSE_DECISION_PROMPT.format(
        compound=compound,
        sentence=sentence,
        literal_exemplars="\n".join(f"- {x}" for x in literal_exemplars) or "-",
        literal_cues="\n".join(f"- {x}" for x in literal_cues) or "-",
        figurative_cues="\n".join(f"- {x}" for x in figurative_cues) or "-",
    )
    decision = llm.generate_json(decision_prompt, cache_name="sense_decision")

    return SenseAnalysis(
        sense=normalize_sense_label(decision.get("sense", "idiomatic")),
        literal_exemplars=literal_exemplars,
        literal_cues=literal_cues,
        figurative_cues=figurative_cues,
    )


def classify_sense_single_step(
    compound: str, sentence: str, llm: LLMClient
) -> SenseAnalysis:
    """Single-call advanced sense classification."""
    prompt = _SENSE_SINGLE_STEP_PROMPT.format(compound=compound, sentence=sentence)
    result = llm.generate_json(prompt, cache_name="sense_classify_single_step")
    return SenseAnalysis(
        sense=normalize_sense_label(result.get("sense", "idiomatic")),
        literal_exemplars=result.get("literal_exemplars", []),
        literal_cues=result.get("literal_cues", []),
        figurative_cues=result.get("figurative_cues", []),
    )


def classify_sense_baseline(compound: str, sentence: str, llm: LLMClient) -> str:
    """Minimal sense classification prompt for baseline comparison."""
    prompt = _BASELINE_SENSE_PROMPT.format(compound=compound, sentence=sentence)
    result = llm.generate_json(prompt, cache_name="sense_classify_baseline")
    return normalize_sense_label(result.get("sense", "idiomatic"))
