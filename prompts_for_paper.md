# Prompt Templates Used in the Pipeline

All prompts are sent verbatim to the LLM (gpt-5.2, reasoning effort = `none`). Inputs (`{compound}`, `{sentence}`) are kept in their source language per the project rule **never translate PIEs or sentences to English in LLM prompts**.


## Routing

| Items | Language tag | Prompt language used |
| --- | --- | --- |
| EN train/dev/test/xeval | `EN` | English templates |
| PT train/dev/test/xeval | `PT` | Portuguese templates (with PT examples) |
| 15 zero-shot test languages (Chinese, Georgian, Greek, Igbo, Kazakh, Norwegian, Portuguese-Brazil, Portuguese-Portugal, Russian, Serbian, Slovak, Slovenian, Spanish-Ecuador, Turkish, Uzbek) | the language string | English templates (input data verbatim in source language; LLM mirrors source language in its outputs) |


## 1. Sense classification — Basic (control prompt)

Used only as the control in `evaluate-sense` to measure the gain from the advanced prompt. Reported pool-level accuracy: 84% on tune (EN+PT).


### English (basic)

```
You are an expert linguist classifying a potentially idiomatic expression in context.

Expression: "{compound}"
Context sentence: "{sentence}"

Is the expression used idiomatically or literally in this sentence?

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}
```


### Portuguese (basic)

```
Você é um linguista especialista classificando uma expressão potencialmente idiomática em contexto.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

A expressão está sendo usada de forma idiomática ou literal nesta frase?

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}
```


## 2. Sense classification — Advanced (used in the actual pipeline)

Single-call advanced prompt with a dataset-aligned **definitions block** injected. This is the prompt used for tune, heldout, and all 15 zero-shot test languages (Phase 1 of the pipeline). Reported pool-level accuracy: 94% on tune.


*Reading note for the paper: the only difference between the EN and PT versions is the language of the instructions and the example list inside the definitions block. The structure is identical.*


### English (advanced)

```
You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Definitions for this task:

- "idiomatic": the expression is used in its CONVENTIONAL fixed meaning — the sense English speakers automatically attach to the multi-word phrase. The conventional referent may be ABSTRACT (e.g. "elbow grease" = effort, "piece of cake" = something easy) or CONCRETE (e.g. "flower child" = a hippie, "silver bullet" = a single decisive solution, "rat race" = exhausting routine).

- "literal": the expression is NOT used in its conventional fixed sense. Either the component words are interpreted individually, OR the phrase is metaphorically extended to a different referent.
  Examples: "elbow grease" describing actual grease near someone's elbow; "piece of cake" describing an actual slice of cake; "flower child" describing a child holding flowers; "silver bullet" describing a literal silver-colored bullet.

Both readings can describe physical scenes. The decisive question is: does the speaker mean the *conventional fixed sense* of the multi-word expression, or are they using the words in some other way?

Analyze the expression in this sentence and provide:
1. "sense": "idiomatic" if the speaker means the conventional fixed meaning of the multi-word phrase, otherwise "literal".
2. "literal_exemplars": 3-4 short phrases showing the LITERAL (compositional / metaphorically-extended) reading.
3. "literal_cues": 2-3 visual descriptions of an image depicting the LITERAL reading.
4. "figurative_cues": 2-3 visual descriptions of an image depicting the IDIOMATIC reading.

Return JSON with keys: sense, literal_exemplars, literal_cues, figurative_cues.
```


### Portuguese (advanced)

```
Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

Definições para esta tarefa:

- "idiomatic": a expressão é usada em seu significado CONVENCIONAL fixo — o sentido que falantes nativos atribuem automaticamente à expressão multi-palavra como uma unidade. O referente convencional pode ser ABSTRATO (raro em PT) ou CONCRETO (comum em PT).
  Exemplos: "roda gigante" = a roda-gigante de parque; "pronto socorro" = o departamento hospitalar de emergência; "secretária eletrônica" = a caixa postal/voicemail; "puro sangue" = cavalo de raça; "longa metragem" = filme de longa duração; "cerca viva" = a sebe de plantas; "juízo final" = o julgamento final religioso.

- "literal": a expressão NÃO é usada em seu sentido convencional fixo. Ou as palavras são interpretadas composicionalmente, OU a frase é estendida metaforicamente para outro referente.
  Exemplos: "arma branca" descrevendo uma arma de cor branca (não a definição policial); "cerca viva humana" descrevendo pessoas formando uma barreira; "gelo seco" descrevendo gelo derretendo no fim do inverno (não o composto químico); "roda gigante" descrevendo uma roda fisicamente grande de moinho.

A pergunta decisiva: o falante usa o sentido CONVENCIONAL fixo da expressão multi-palavra, ou usa as palavras de outra maneira?

Analise a expressão na frase e forneça:
1. "sense": "idiomatic" se o falante usa o sentido convencional fixo da expressão multi-palavra; caso contrário "literal".
2. "literal_exemplars": 3-4 frases curtas mostrando a leitura LITERAL (composicional / metaforicamente estendida).
3. "literal_cues": 2-3 descrições visuais de uma imagem retratando a leitura LITERAL.
4. "figurative_cues": 2-3 descrições visuais de uma imagem retratando a leitura IDIOMÁTICA.

Retorne JSON com as chaves: sense, literal_exemplars, literal_cues, figurative_cues.
```


## 3. Paraphrase generation (Phase 2)

Triggered only when sense is *idiomatic*. For *literal* items the original sentence is used as the paraphrase (no LLM call).


### English (paraphrase)

```
You are an expert linguist.

"{sentence}"

Rewrite the full sentence by replacing the expression "{compound}" with a plain phrase that expresses its conventional meaning in this context. The conventional referent may be abstract (e.g. effort, easiness) or a concrete entity (e.g. ferris wheel, voicemail). Keep it concise.

Return JSON with key "paraphrase" containing the rewritten sentence.
```


### Portuguese (paraphrase)

```
Você é um linguista especialista.

"{sentence}"

Reescreva a frase completa substituindo a expressão "{compound}" por uma frase direta que expresse seu significado convencional neste contexto. O referente convencional pode ser uma entidade concreta (ex.: roda-gigante de parque, caixa postal, pronto-socorro hospitalar) ou abstrato. Seja conciso.

Retorne JSON com a chave "paraphrase" contendo a frase reescrita.
```


## 4. Phase 5 — LLM rank-1 refinement

Used by the `full` configuration only. After Phase 4 demotes the predicted distractor, this prompt asks the LLM to choose between the two top candidates in the cluster matching the predicted sense. The candidate captions are always in English (provided by the dataset); only one prompt language (English) exists.


### When sense is *idiomatic*

```
You are ranking images by how well they depict an expression's meaning.

Expression: "{compound}"
Context sentence: "{sentence}"

In this sentence, "{compound}" is used in its CONVENTIONAL (idiomatic) meaning — the fixed sense native speakers attach to the multi-word phrase, NOT a compositional reading of the individual words.

A paraphrase of the sentence — with "{compound}" rewritten as its plain conventional meaning — is:
"{paraphrase}"

Visual cues for the correct (idiomatic) reading:
{figurative_cues}

Two candidate images (described by their machine-generated captions):
A) {caption_a}
B) {caption_b}

Which caption better matches the idiomatic meaning above?
Return JSON: {{"choice": "A" or "B"}}
```


### When sense is *literal*

```
You are ranking images by how well they depict an expression's meaning.

Expression: "{compound}"
Context sentence: "{sentence}"

In this sentence, "{compound}" is used LITERALLY — either compositionally (the words mean what they say individually) or as a metaphorical extension to a different referent — NOT the conventional fixed-expression sense.

Visual cues for the correct (literal / compositional) reading:
{literal_cues}

Two candidate images (described by their machine-generated captions):
A) {caption_a}
B) {caption_b}

Which caption better matches the literal meaning above?
Return JSON: {{"choice": "A" or "B"}}
```


## Source locations

| Prompt | File | Constant |
| --- | --- | --- |
| Basic EN | `src/pipeline/sense.py` | `_BASELINE_SENSE_PROMPT_EN` |
| Basic PT | `src/pipeline/sense.py` | `_BASELINE_SENSE_PROMPT_PT` |
| Advanced EN | `src/pipeline/sense.py` | `_SENSE_SINGLE_STEP_PROMPT_EN` + `_SENSE_DEFINITIONS_EN` |
| Advanced PT | `src/pipeline/sense.py` | `_SENSE_SINGLE_STEP_PROMPT_PT` + `_SENSE_DEFINITIONS_PT` |
| Paraphrase EN | `src/pipeline/context.py` | `_PARAPHRASE_PROMPT_EN` |
| Paraphrase PT | `src/pipeline/context.py` | `_PARAPHRASE_PROMPT_PT` |
| Rank-1 idiomatic | `src/pipeline/ranking.py` | `_RANK1_PROMPT_IDIOMATIC` |
| Rank-1 literal | `src/pipeline/ranking.py` | `_RANK1_PROMPT_LITERAL` |
