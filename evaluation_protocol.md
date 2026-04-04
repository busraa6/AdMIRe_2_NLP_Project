# Evaluation Protocol

This note defines how to use the available AdMIRe data splits without mixing tuning and final testing.

## Main Rule

Do not use `data/test/` for model selection, alpha tuning, or method comparisons.

Use `data/test/` only as the final blind zero-shot evaluation set.

## Why

- `data/SubtaskA/` contains the labeled English and Brazilian Portuguese splits.
- `data/test/` contains the multilingual zero-shot test languages.
- The multilingual test data is not a completely unrelated benchmark. According to the task description, the target-language PIEs were created by selecting a subset of English PIEs and translating/adapting them into the target languages.
- This means there can be conceptual overlap between `SubtaskA` and `data/test`, even when the strings are different across languages.

## Practical Split Usage

Use the splits like this:

- `EN/train` and `PT/train`: method development or any supervised fitting you decide to do.
- `EN/dev` and optionally `PT/dev`: hyperparameter tuning, ablations, and baseline comparisons.
- `EN/test` and `PT/test`: held-out labeled checks after decisions are already made.
- `EN/xeval` and `PT/xeval`: extra robustness analysis on the same PIE inventory with different sentences and image names.
- `data/test/*`: final blind-style multilingual evaluation only.

## Important Notes

- `xeval` is not a fully unseen-concept split. The official data description says it contains the same PIEs as train/dev/test, but with different context sentences and image names.
- Because of this, `xeval` is useful for additional analysis, but it should not be treated as a fully independent final test set.
- `data/test/Portuguese-Brazil` is especially close to the PT labeled data and should not be used for tuning.

## Recommended Workflow

1. Develop the approach on `EN/train` and `PT/train`.
2. Compare variants on `EN/dev`.
3. Optionally confirm the same trend on `PT/dev`.
4. Freeze the method.
5. Report labeled checks on `EN/test`, `PT/test`, and optionally `xeval`.
6. Run the frozen system on `data/test/` once for final multilingual outputs.

## Local Overlap Check Summary

Exact string overlap is small across different languages, but conceptual overlap is expected by design.

Observed exact overlap examples:

- `Portuguese-Brazil` vs PT labeled data: `disco voador`, `livro aberto`, `ovelha negra`
- `Portuguese-Portugal` vs PT labeled data: `algodão doce`, `disco voador`, `mercado negro`, `ovelha negra`

For other languages, exact string overlap may be zero while the underlying PIE concept still overlaps via translation.
