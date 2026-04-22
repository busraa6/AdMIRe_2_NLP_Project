## Paraphrase-Conditioned Baseline Results

All experiments below use:
- `sense_mode = single_step`
- `paraphrase_mode = single_step`
- `query_mode = paraphrase`

| Language | Split | Alpha | Overall nDCG@5 | Overall Top-1 | Literal nDCG@5 | Literal Top-1 | Idiomatic nDCG@5 | Idiomatic Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EN | train | 0.0 | 0.8747 | 0.6286 | 0.9297 | 0.7500 | 0.8284 | 0.5263 |
| EN | train | 0.5 | 0.6932 | 0.2714 | 0.8029 | 0.4375 | 0.6009 | 0.1316 |
| EN | train | 1.0 | 0.6688 | 0.2286 | 0.7654 | 0.3750 | 0.5876 | 0.1053 |
| PT | train | 0.0 | 0.8292 | 0.5625 | 0.8161 | 0.5263 | 0.8483 | 0.6154 |
| PT | train | 0.5 | 0.7152 | 0.3438 | 0.7696 | 0.4737 | 0.6356 | 0.1538 |
| PT | train | 1.0 | 0.6741 | 0.2812 | 0.7112 | 0.3684 | 0.6199 | 0.1538 |

For both English and Portuguese, the best paraphrase-conditioned baseline is obtained with `alpha = 0.0`, indicating that image-only candidate representations remain strongest even when the query sentence is replaced with an LLM-generated paraphrase. Performance drops substantially at `alpha = 1.0`, suggesting that caption-only candidate representations are much weaker in this setting.

## Paraphrase-Conditioned Baseline Results (Two-Step Paraphrase)

All experiments below use:
- `sense_mode = single_step`
- `paraphrase_mode = two_step`
- `query_mode = paraphrase`

| Language | Split | Alpha | Overall nDCG@5 | Overall Top-1 | Literal nDCG@5 | Literal Top-1 | Idiomatic nDCG@5 | Idiomatic Top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EN | train | 0.0 | 0.8454 | 0.5714 | 0.9245 | 0.7500 | 0.7787 | 0.4211 |
| EN | train | 0.5 | 0.6859 | 0.2571 | 0.8029 | 0.4375 | 0.5875 | 0.1053 |
| EN | train | 1.0 | 0.6619 | 0.2286 | 0.7654 | 0.3750 | 0.5748 | 0.1053 |
| PT | train | 0.0 | 0.8249 | 0.5625 | 0.8161 | 0.5263 | 0.8377 | 0.6154 |
| PT | train | 0.5 | 0.7112 | 0.3438 | 0.7696 | 0.4737 | 0.6257 | 0.1538 |
| PT | train | 1.0 | 0.6738 | 0.2812 | 0.7106 | 0.3684 | 0.6199 | 0.1538 |
