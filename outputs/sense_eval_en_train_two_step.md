## Sense Evaluation

Language: `EN`
Split: `train`
Advanced mode: `two_step`

### Baseline Prompt Schema

```text
You are an expert linguist classifying a potentially idiomatic expression in context.

Expression: "{compound}"
Context sentence: "{sentence}"

Is the expression used idiomatically or literally in this sentence?

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}
```

### Advanced Prompt Schemas

#### Scaffold

```text
You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Before deciding whether the usage is literal or idiomatic, first analyze both interpretations.

Return JSON with keys:
- "literal_exemplars": 3-4 short phrases showing the LITERAL meaning of "{compound}".
- "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
- "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Do not decide the final sense yet.
```

#### Decision

```text
You are an expert linguist deciding whether a potentially idiomatic expression is literal or idiomatic in context.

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
{{"sense": "idiomatic" or "literal"}}
```



### Baseline Prompt

- Accuracy: `0.8857`
- Items: `70`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 35 | 3 |
| literal | 5 | 27 |

### Advanced Prompt (Two-Step)

- Accuracy: `0.9286`
- Items: `70`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 38 | 0 |
| literal | 5 | 27 |
