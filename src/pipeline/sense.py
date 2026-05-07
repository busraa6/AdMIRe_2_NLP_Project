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


# --- Definition blocks (the dataset's labeling convention) -------------------
#
# This dataset uses a specific convention that differs from the LLM's default
# notion of "idiomatic = figurative":
#   - "idiomatic"  → the expression denotes its CONVENTIONAL FIXED meaning,
#                    the sense native speakers learn for the multi-word phrase
#                    as a unit. This referent may be CONCRETE (ferris wheel,
#                    voicemail, hedge) or ABSTRACT (effort, easiness).
#   - "literal"    → the expression is NOT used in its conventional fixed sense.
#                    Either the words are interpreted compositionally, or the
#                    phrase is metaphorically extended to a different referent.

_SENSE_DEFINITIONS_EN = """Definitions for this task:

- "idiomatic": the expression is used in its CONVENTIONAL fixed meaning — the sense English speakers automatically attach to the multi-word phrase. The conventional referent may be ABSTRACT (e.g. "elbow grease" = effort, "piece of cake" = something easy) or CONCRETE (e.g. "flower child" = a hippie, "silver bullet" = a single decisive solution, "rat race" = exhausting routine).

- "literal": the expression is NOT used in its conventional fixed sense. Either the component words are interpreted individually, OR the phrase is metaphorically extended to a different referent.
  Examples: "elbow grease" describing actual grease near someone's elbow; "piece of cake" describing an actual slice of cake; "flower child" describing a child holding flowers; "silver bullet" describing a literal silver-colored bullet.

Both readings can describe physical scenes. The decisive question is: does the speaker mean the *conventional fixed sense* of the multi-word expression, or are they using the words in some other way?"""


_SENSE_DEFINITIONS_PT = """Definições para esta tarefa:

- "idiomatic": a expressão é usada em seu significado CONVENCIONAL fixo — o sentido que falantes nativos atribuem automaticamente à expressão multi-palavra como uma unidade. O referente convencional pode ser ABSTRATO (raro em PT) ou CONCRETO (comum em PT).
  Exemplos: "roda gigante" = a roda-gigante de parque; "pronto socorro" = o departamento hospitalar de emergência; "secretária eletrônica" = a caixa postal/voicemail; "puro sangue" = cavalo de raça; "longa metragem" = filme de longa duração; "cerca viva" = a sebe de plantas; "juízo final" = o julgamento final religioso.

- "literal": a expressão NÃO é usada em seu sentido convencional fixo. Ou as palavras são interpretadas composicionalmente, OU a frase é estendida metaforicamente para outro referente.
  Exemplos: "arma branca" descrevendo uma arma de cor branca (não a definição policial); "cerca viva humana" descrevendo pessoas formando uma barreira; "gelo seco" descrevendo gelo derretendo no fim do inverno (não o composto químico); "roda gigante" descrevendo uma roda fisicamente grande de moinho.

A pergunta decisiva: o falante usa o sentido CONVENCIONAL fixo da expressão multi-palavra, ou usa as palavras de outra maneira?"""


# --- EN prompts --------------------------------------------------------------

_SENSE_SCAFFOLD_PROMPT_EN = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

{definitions}

Before deciding the final sense, list both possible readings.

Return JSON with keys:
- "literal_exemplars": 3-4 short phrases showing the LITERAL (compositional or metaphorically-extended) reading of "{compound}".
- "literal_cues": 2-3 visual descriptions of an image depicting the LITERAL reading.
- "figurative_cues": 2-3 visual descriptions of an image depicting the IDIOMATIC reading (the conventional fixed sense).

Do not decide the final sense yet."""


_SENSE_DECISION_PROMPT_EN = """You are an expert linguist deciding the sense of a potentially idiomatic expression.

Expression: "{compound}"
Context sentence: "{sentence}"

{definitions}

Literal exemplars (compositional / extended readings):
{literal_exemplars}

Visual cues for the LITERAL reading:
{literal_cues}

Visual cues for the IDIOMATIC reading (conventional fixed sense):
{figurative_cues}

Decide which reading the sentence actually expresses. If the speaker means the conventional fixed sense of the multi-word phrase, answer "idiomatic". Otherwise answer "literal".

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}"""


_SENSE_SINGLE_STEP_PROMPT_EN = """You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

{definitions}

Analyze the expression in this sentence and provide:
1. "sense": "idiomatic" if the speaker means the conventional fixed meaning of the multi-word phrase, otherwise "literal".
2. "literal_exemplars": 3-4 short phrases showing the LITERAL (compositional / metaphorically-extended) reading.
3. "literal_cues": 2-3 visual descriptions of an image depicting the LITERAL reading.
4. "figurative_cues": 2-3 visual descriptions of an image depicting the IDIOMATIC reading.

Return JSON with keys: sense, literal_exemplars, literal_cues, figurative_cues."""


_BASELINE_SENSE_PROMPT_EN = """You are an expert linguist classifying a potentially idiomatic expression in context.

Expression: "{compound}"
Context sentence: "{sentence}"

{definitions}

Does the speaker use the CONVENTIONAL fixed meaning of "{compound}" (label "idiomatic"), or use it in some other way (label "literal")?

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}"""


# --- PT prompts --------------------------------------------------------------

_SENSE_SCAFFOLD_PROMPT_PT = """Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

{definitions}

Antes de decidir o sentido final, liste as duas leituras possíveis.

Retorne JSON com as chaves:
- "literal_exemplars": 3-4 frases curtas mostrando a leitura LITERAL (composicional ou metaforicamente estendida) de "{compound}".
- "literal_cues": 2-3 descrições visuais de uma imagem retratando a leitura LITERAL.
- "figurative_cues": 2-3 descrições visuais de uma imagem retratando a leitura IDIOMÁTICA (sentido convencional fixo).

Ainda não decida o sentido final."""


_SENSE_DECISION_PROMPT_PT = """Você é um linguista especialista decidindo o sentido de uma expressão potencialmente idiomática.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

{definitions}

Exemplos literais (leituras composicionais / estendidas):
{literal_exemplars}

Pistas visuais para a leitura LITERAL:
{literal_cues}

Pistas visuais para a leitura IDIOMÁTICA (sentido convencional fixo):
{figurative_cues}

Decida qual leitura a frase realmente expressa. Se o falante usa o sentido convencional fixo da expressão multi-palavra, responda "idiomatic". Caso contrário, responda "literal".

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}"""


_SENSE_SINGLE_STEP_PROMPT_PT = """Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

{definitions}

Analise a expressão na frase e forneça:
1. "sense": "idiomatic" se o falante usa o sentido convencional fixo da expressão multi-palavra; caso contrário "literal".
2. "literal_exemplars": 3-4 frases curtas mostrando a leitura LITERAL (composicional / metaforicamente estendida).
3. "literal_cues": 2-3 descrições visuais de uma imagem retratando a leitura LITERAL.
4. "figurative_cues": 2-3 descrições visuais de uma imagem retratando a leitura IDIOMÁTICA.

Retorne JSON com as chaves: sense, literal_exemplars, literal_cues, figurative_cues."""


_BASELINE_SENSE_PROMPT_PT = """Você é um linguista especialista classificando uma expressão potencialmente idiomática em contexto.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

{definitions}

O falante usa o sentido CONVENCIONAL fixo de "{compound}" (rótulo "idiomatic") ou o usa de outra forma (rótulo "literal")?

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}"""


def _prompt_language(language: str) -> str:
    return "PT" if language.upper() == "PT" else "EN"


def get_sense_prompt_schemas(language: str, sense_mode: str) -> dict[str, str]:
    lang = _prompt_language(language)
    defs = _SENSE_DEFINITIONS_PT if lang == "PT" else _SENSE_DEFINITIONS_EN
    # Pre-inject the {definitions} block; downstream callers only fill in
    # {compound}, {sentence}, and (for the decision step) the cue fields.
    payload = {
        "baseline": (_BASELINE_SENSE_PROMPT_PT if lang == "PT" else _BASELINE_SENSE_PROMPT_EN)
            .replace("{definitions}", defs),
    }
    if sense_mode == "single_step":
        payload["advanced"] = (
            _SENSE_SINGLE_STEP_PROMPT_PT if lang == "PT" else _SENSE_SINGLE_STEP_PROMPT_EN
        ).replace("{definitions}", defs)
    else:
        payload["advanced_scaffold"] = (
            _SENSE_SCAFFOLD_PROMPT_PT if lang == "PT" else _SENSE_SCAFFOLD_PROMPT_EN
        ).replace("{definitions}", defs)
        payload["advanced_decision"] = (
            _SENSE_DECISION_PROMPT_PT if lang == "PT" else _SENSE_DECISION_PROMPT_EN
        ).replace("{definitions}", defs)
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
