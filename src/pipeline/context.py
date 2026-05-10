"""Phase 2: Contextual representation (paraphrase generation)."""

from __future__ import annotations

from src.models.llm import LLMClient
from src.pipeline.sense import SenseAnalysis


_PARAPHRASE_PROMPT_EN = """You are an expert linguist.

"{sentence}"

Rewrite the full sentence by replacing the expression "{compound}" with a plain phrase that expresses its conventional meaning in this context. The conventional referent may be abstract (e.g. effort, easiness) or a concrete entity (e.g. ferris wheel, voicemail). Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence."""


_PARAPHRASE_PROMPT_PT = """Você é um linguista especialista.

"{sentence}"

Reescreva a frase completa substituindo a expressão "{compound}" por uma frase direta que expresse seu significado convencional neste contexto. O referente convencional pode ser uma entidade concreta (ex.: roda-gigante de parque, caixa postal, pronto-socorro hospitalar) ou abstrato. Seja conciso.

Retorne JSON com a chave "paraphrase" contendo a frase reescrita."""


def _prompt_language(language: str) -> str:
    return "PT" if language.upper() == "PT" else "EN"


def get_context_prompt_schemas(language: str) -> dict[str, str]:
    """Return the single-step paraphrase prompt template for `language`."""
    lang = _prompt_language(language)
    return {
        "paraphrase": _PARAPHRASE_PROMPT_PT if lang == "PT" else _PARAPHRASE_PROMPT_EN,
    }


def generate_context(
    compound: str,
    sentence: str,
    sense: SenseAnalysis,
    llm: LLMClient,
    language: str = "EN",
    *,
    trace: dict | None = None,
) -> str:
    """Generate contextual text representation.

    If idiomatic → ask the LLM to rewrite the sentence with the expression
    replaced by its conventional meaning.
    If literal → keep the original sentence as-is (paraphrase would be a no-op).

    If `trace` is provided, populated with the prompt and parsed response so
    precompute.py can dump them to a human-readable TSV.
    """
    if sense.sense == "literal":
        return sentence

    paraphrase_prompt = get_context_prompt_schemas(language)["paraphrase"].format(
        compound=compound,
        sentence=sentence,
    )
    result = llm.generate_json(paraphrase_prompt, cache_name="paraphrase_single_step")

    if trace is not None:
        trace.update({
            "paraphrase_prompt": paraphrase_prompt,
            "paraphrase_response": result,
        })

    return result.get("paraphrase", sentence)
