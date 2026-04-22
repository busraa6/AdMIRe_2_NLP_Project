## Sense Evaluation

Language: `PT`
Split: `train`
Advanced mode: `single_step`

### Baseline Prompt Schema

```text
Você é um linguista especialista classificando uma expressão potencialmente idiomática em contexto.

Expressão: "{compound}"
Frase de contexto: "{sentence}"

A expressão está sendo usada de forma idiomática ou literal nesta frase?

Retorne JSON com apenas uma chave:
{{"sense": "idiomatic" or "literal"}}
```

### Advanced Prompt Schema

```text
Você é um linguista especialista analisando expressões potencialmente idiomáticas (PIEs).

Expressão: "{compound}"
Frase de contexto: "{sentence}"

Analise essa expressão no contexto e forneça:
1. "sense": A expressão é usada de forma "idiomatic" (figurada) ou "literal" (literal) nesta frase?
2. "literal_exemplars": Dê 3-4 frases curtas mostrando o significado LITERAL de "{compound}".
3. "literal_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado LITERAL.
4. "figurative_cues": 2-3 descrições visuais do que apareceria em uma imagem retratando o significado FIGURATIVO/IDIOMÁTICO.

Retorne JSON com as chaves: sense, literal_exemplars, literal_cues, figurative_cues.
```



### Baseline Prompt

- Accuracy: `0.6875`
- Items: `32`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 4 | 9 |
| literal | 1 | 18 |

### Advanced Prompt (Single-Step)

- Accuracy: `0.5938`
- Items: `32`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 5 | 8 |
| literal | 5 | 14 |
