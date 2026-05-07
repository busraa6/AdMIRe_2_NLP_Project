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


_SENSE_SCAFFOLD_PROMPT_EN = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Before deciding whether the usage is literal or idiomatic, first analyze both interpretations.

Return JSON with keys:
- "literal_exemplars": 3-4 short phrases showing the LITERAL meaning of "{compound}".
- "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
- "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Do not decide the final sense yet."""


_SENSE_DECISION_PROMPT_EN = """You are an expert linguist deciding whether a potentially idiomatic expression is literal or idiomatic in context.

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


_SENSE_SINGLE_STEP_PROMPT_EN = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Analyze this expression in its context and provide:
1. "sense": Is the expression used "idiomatic" (figuratively) or "literal" (literally) in this sentence?
2. "literal_exemplars": Give 3-4 short phrases showing the LITERAL meaning of "{compound}".
3. "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
4. "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Return JSON with keys: sense, literal_exemplars, literal_cues, figurative_cues."""


_BASELINE_SENSE_PROMPT_EN = """You are an expert linguist classifying a potentially idiomatic expression in context.

Expression: "{compound}"
Context sentence: "{sentence}"

Is the expression used idiomatically or literally in this sentence?

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}"""


_SENSE_SCAFFOLD_PROMPT_PT = """Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

Antes de decidir se o uso é literal ou idiomático, primeiro analise as duas interpretações.

Retorne JSON com as chaves:
- "literal_exemplars": 3-4 frases curtas mostrando o significado LITERAL de "{compound}".
- "literal_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado LITERAL.
- "figurative_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado FIGURATIVO/IDIOMÁTICO.

Ainda não decida o sentido final."""


_SENSE_DECISION_PROMPT_PT = """Você é um linguista especialista decidindo se uma expressão potencialmente idiomática está sendo usada de forma literal ou idiomática no contexto.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

Exemplos literais:
{literal_exemplars}

Pistas visuais literais:
{literal_cues}

Pistas visuais figurativas:
{figurative_cues}

Agora decida o rótulo final.

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}"""


_SENSE_SINGLE_STEP_PROMPT_PT = """Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

Analise essa expressão no contexto e forneça:
1. "sense": A expressão é usada de forma "idiomatic" (figurada) ou "literal" (literal) nesta frase?
2. "literal_exemplars": Dê 3-4 frases curtas mostrando o significado LITERAL de "{compound}".
3. "literal_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado LITERAL.
4. "figurative_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado FIGURATIVO/IDIOMÁTICO.

Retorne JSON com as chaves: sense, literal_exemplars, literal_cues, figurative_cues."""


_BASELINE_SENSE_PROMPT_PT = """Você é um linguista especialista classificando uma expressão potencialmente idiomática em contexto.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

A expressão está sendo usada de forma idiomática ou literal nesta frase?

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}"""


def _prompt_language(language: str) -> str:
    return "PT" if language.upper() == "PT" else "EN"


def get_sense_prompt_schemas(language: str, sense_mode: str) -> dict[str, str]:
    lang = _prompt_language(language)
    payload = {
        "baseline": _BASELINE_SENSE_PROMPT_PT if lang == "PT" else _BASELINE_SENSE_PROMPT_EN,
    }
    if sense_mode == "single_step":
        payload["advanced"] = _SENSE_SINGLE_STEP_PROMPT_PT if lang == "PT" else _SENSE_SINGLE_STEP_PROMPT_EN
    else:
        payload["advanced_scaffold"] = _SENSE_SCAFFOLD_PROMPT_PT if lang == "PT" else _SENSE_SCAFFOLD_PROMPT_EN
        payload["advanced_decision"] = _SENSE_DECISION_PROMPT_PT if lang == "PT" else _SENSE_DECISION_PROMPT_EN
    return payload


def normalize_sense_label(value: str | None) -> str:
    """Normalize model output to one of: idiomatic, literal."""
    text = (value or "").strip().lower()
    if "literal" in text:
        return "literal"
    if "idiom" in text or "figur" in text:
        return "idiomatic"
    return "idiomatic"


def classify_sense(
    compound: str, sentence: str, llm: LLMClient, language: str = "EN",
    *, trace: dict | None = None,
) -> SenseAnalysis:
    """Two-stage sense classification with literal-first scaffolding.

    If `trace` is provided, populated with prompts and parsed responses for both
    stages (used by precompute.py to dump human-readable TSVs).
    """
    schemas = get_sense_prompt_schemas(language, "two_step")
    scaffold_prompt = schemas["advanced_scaffold"].format(compound=compound, sentence=sentence)
    scaffold = llm.generate_json(scaffold_prompt, cache_name="sense_scaffold")

    literal_exemplars = scaffold.get("literal_exemplars", [])
    literal_cues = scaffold.get("literal_cues", [])
    figurative_cues = scaffold.get("figurative_cues", [])

    decision_prompt = schemas["advanced_decision"].format(
        compound=compound,
        sentence=sentence,
        literal_exemplars="\n".join(f"- {x}" for x in literal_exemplars) or "-",
        literal_cues="\n".join(f"- {x}" for x in literal_cues) or "-",
        figurative_cues="\n".join(f"- {x}" for x in figurative_cues) or "-",
    )
    decision = llm.generate_json(decision_prompt, cache_name="sense_decision")

    if trace is not None:
        trace.update({
            "scaffold_prompt": scaffold_prompt,
            "scaffold_response": scaffold,
            "decision_prompt": decision_prompt,
            "decision_response": decision,
        })

    return SenseAnalysis(
        sense=normalize_sense_label(decision.get("sense", "idiomatic")),
        literal_exemplars=literal_exemplars,
        literal_cues=literal_cues,
        figurative_cues=figurative_cues,
    )


def classify_sense_single_step(
    compound: str, sentence: str, llm: LLMClient, language: str = "EN",
    *, trace: dict | None = None,
) -> SenseAnalysis:
    """Single-call advanced sense classification."""
    prompt = get_sense_prompt_schemas(language, "single_step")["advanced"].format(
        compound=compound,
        sentence=sentence,
    )
    result = llm.generate_json(prompt, cache_name="sense_classify_single_step")

    if trace is not None:
        trace.update({
            "single_step_prompt": prompt,
            "single_step_response": result,
        })

    return SenseAnalysis(
        sense=normalize_sense_label(result.get("sense", "idiomatic")),
        literal_exemplars=result.get("literal_exemplars", []),
        literal_cues=result.get("literal_cues", []),
        figurative_cues=result.get("figurative_cues", []),
    )


def classify_sense_baseline(
    compound: str, sentence: str, llm: LLMClient, language: str = "EN"
) -> str:
    """Minimal sense classification prompt for baseline comparison."""
    prompt = get_sense_prompt_schemas(language, "single_step")["baseline"].format(
        compound=compound,
        sentence=sentence,
    )
    result = llm.generate_json(prompt, cache_name="sense_classify_baseline")
    return normalize_sense_label(result.get("sense", "idiomatic"))
