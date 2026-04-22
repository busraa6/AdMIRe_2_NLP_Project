## Sense Evaluation

Language: `EN`
Split: `train`
Advanced mode: `single_step`

### Baseline Prompt Schema

```text
You are an expert linguist classifying a potentially idiomatic expression in context.

Expression: "{compound}"
Context sentence: "{sentence}"

Is the expression used idiomatically or literally in this sentence?

Return JSON with one key only:
{{"sense": "idiomatic" or "literal"}}
```

### Advanced Prompt Schema

```text
You are an expert linguist analyzing potentially idiomatic expressions (PIEs).

Expression: "{compound}"
Context sentence: "{sentence}"

Analyze this expression in its context and provide:
1. "sense": Is the expression used "idiomatic" (figuratively) or "literal" (literally) in this sentence?
2. "literal_exemplars": Give 3-4 short phrases showing the LITERAL meaning of "{compound}".
3. "literal_cues": 2-3 visual descriptions of what you would see in an image depicting the LITERAL meaning.
4. "figurative_cues": 2-3 visual descriptions of what you would see in an image depicting the FIGURATIVE/IDIOMATIC meaning.

Return JSON with keys: sense, literal_exemplars, literal_cues, figurative_cues.
```



### Baseline Prompt

- Accuracy: `0.8857`
- Items: `70`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 35 | 3 |
| literal | 5 | 27 |

### Advanced Prompt (Single-Step)

- Accuracy: `0.9286`
- Items: `70`

| Gold \ Pred | idiomatic | literal |
| --- | ---: | ---: |
| idiomatic | 38 | 0 |
| literal | 5 | 27 |
