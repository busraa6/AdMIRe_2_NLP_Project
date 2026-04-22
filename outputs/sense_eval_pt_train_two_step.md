## Sense Evaluation

Language: `PT`
Split: `train`
Advanced mode: `two_step`

### Baseline Prompt Schema

```text
Você é um linguista especialista classificando uma expressão potencialmente idiomática em contexto.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

A expressão está sendo usada de forma idiomática ou literal nesta frase?

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}
```

### Advanced Prompt Schemas

#### Scaffold

```text
Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

Antes de decidir se o uso é literal ou idiomático, primeiro analise as duas interpretações.

Retorne JSON com as chaves:
- "literal_exemplars": 3-4 frases curtas mostrando o significado LITERAL de "{compound}".
- "literal_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado LITERAL.
- "figurative_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado FIGURATIVO/IDIOMÁTICO.

Ainda não decida o sentido final.
```

#### Decision

```text
Você é um linguista especialista decidindo se uma expressão potencialmente idiomática está sendo usada de forma literal ou idiomática no contexto.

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
{{"sense": "idiomatic" or "literal"}}
```



### Baseline Prompt

- Accuracy: `0.6875`
- Items: `32`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 4 | 9 |
| literal | 1 | 18 |

### Advanced Prompt (Two-Step)

- Accuracy: `0.6250`
- Items: `32`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 5 | 8 |
| literal | 4 | 15 |
