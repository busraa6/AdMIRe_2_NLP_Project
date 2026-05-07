"""Phase 2: Contextual representation (paraphrase generation)."""

from __future__ import annotations

from src.models.llm import LLMClient
from src.pipeline.sense import SenseAnalysis


def _sentence_with_blank(sentence: str, compound: str) -> str:
    """Replace the first occurrence of the compound with a blank."""
    if compound in sentence:
        return sentence.replace(compound, "_____", 1)
    return sentence


_MEANING_PROMPT_EN = """You are an expert linguist.

In this sentence, "{blanked_sentence}" the blank stands for the conventional meaning of a multi-word expression. Fill in the blank with a short, plain phrase that captures that conventional meaning in context. The conventional referent may be abstract (e.g. "effort") or concrete (e.g. "ferris wheel", "voicemail").

Return JSON with key "meaning" containing only the short phrase that fills the blank, not the full sentence."""


_MEANING_PROMPT_PT = """Você é um linguista especialista.

Nesta frase, "{blanked_sentence}" a lacuna representa o significado convencional de uma expressão multi-palavra. Preencha a lacuna com uma frase curta e direta que capture esse significado convencional no contexto. O referente convencional pode ser concreto (ex.: "roda-gigante de parque", "caixa postal") ou abstrato.

Retorne JSON com a chave "meaning" contendo apenas a frase curta que preenche a lacuna, e não a frase completa."""


_SINGLE_STEP_PARAPHRASE_PROMPT_EN = """You are an expert linguist.

"{sentence}"

Rewrite the full sentence by replacing the expression "{compound}" with a plain phrase that expresses its conventional meaning in this context. The conventional referent may be abstract (e.g. effort, easiness) or a concrete entity (e.g. ferris wheel, voicemail). Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence."""


_SINGLE_STEP_PARAPHRASE_PROMPT_PT = """Você é um linguista especialista.

"{sentence}"

Reescreva a frase completa substituindo a expressão "{compound}" por uma frase direta que expresse seu significado convencional neste contexto. O referente convencional pode ser uma entidade concreta (ex.: roda-gigante de parque, caixa postal, pronto-socorro hospitalar) ou abstrato. Seja conciso.

Retorne JSON com a chave "paraphrase" contendo a frase reescrita."""


_PARAPHRASE_PROMPT_EN = """You are an expert linguist.

"{sentence}"

Use this conventional meaning of the expression:
{compound} = {meaning}

Rewrite the full sentence by replacing the expression "{compound}" with that conventional meaning. Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence."""


_PARAPHRASE_PROMPT_PT = """Você é um linguista especialista.

"{sentence}"

Use este significado convencional da expressão:
{compound} = {meaning}

Reescreva a frase completa substituindo a expressão "{compound}" por esse significado convencional. Seja conciso.

Retorne JSON com a chave "paraphrase" contendo a frase reescrita."""


def _prompt_language(language: str) -> str:
    return "PT" if language.upper() == "PT" else "EN"


def get_context_prompt_schemas(language: str, paraphrase_mode: str) -> dict[str, str]:
    lang = _prompt_language(language)
    meaning_prompt = _MEANING_PROMPT_PT if lang == "PT" else _MEANING_PROMPT_EN
    single_prompt = _SINGLE_STEP_PARAPHRASE_PROMPT_PT if lang == "PT" else _SINGLE_STEP_PARAPHRASE_PROMPT_EN
    two_step_prompt = _PARAPHRASE_PROMPT_PT if lang == "PT" else _PARAPHRASE_PROMPT_EN
    payload = {"single_step": single_prompt, "two_step": two_step_prompt}
    if paraphrase_mode == "two_step":
        payload["meaning"] = meaning_prompt
    return payload


def generate_context(
    compound: str,
    sentence: str,
    sense: SenseAnalysis,
    llm: LLMClient,
    paraphrase_mode: str = "two_step",
    language: str = "EN",
    *,
    trace: dict | None = None,
) -> str:
    """Generate contextual text representation.

    If idiomatic: generate a non-figurative paraphrase.
    If literal: keep the original sentence.

    If `trace` is provided, populated with prompts and parsed responses for the
    meaning + paraphrase stages (used by precompute.py for human-readable TSVs).
    """
    if sense.sense == "literal":
        return sentence

    schemas = get_context_prompt_schemas(language, paraphrase_mode)

    if paraphrase_mode == "single_step":
        paraphrase_prompt = schemas["single_step"].format(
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

    meaning_prompt = schemas["meaning"].format(
        blanked_sentence=_sentence_with_blank(sentence, compound),
    )
    meaning_result = llm.generate_json(meaning_prompt, cache_name="paraphrase_meaning")
    meaning = str(meaning_result.get("meaning", "")).strip() or compound

    paraphrase_prompt = schemas["two_step"].format(
        compound=compound,
        sentence=sentence,
        meaning=meaning,
    )
    result = llm.generate_json(paraphrase_prompt, cache_name="paraphrase")

    if trace is not None:
        trace.update({
            "meaning_prompt": meaning_prompt,
            "meaning_response": meaning_result,
            "paraphrase_prompt": paraphrase_prompt,
            "paraphrase_response": result,
        })

    return result.get("paraphrase", sentence)
