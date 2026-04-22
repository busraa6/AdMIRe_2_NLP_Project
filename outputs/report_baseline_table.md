## Baseline Results

The table below summarizes baseline performance on split(s) `train` for EN, PT across query modes (`compound`, `sentence`) and fusion weights (`alpha = 0, 0.5, 1`).

| Language | Split | Query | Alpha | Overall nDCG@5 | Overall Top-1 | Literal nDCG@5 | Literal Top-1 | Idiomatic nDCG@5 | Idiomatic Top-1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EN | train | compound | 0 | 0.7298 | 0.4000 | 0.9233 | 0.7812 | 0.5668 | 0.0789 |
| EN | train | compound | 0.5 | 0.6526 | 0.2143 | 0.7956 | 0.4062 | 0.5321 | 0.0526 |
| EN | train | compound | 1 | 0.6409 | 0.2286 | 0.7532 | 0.3750 | 0.5463 | 0.1053 |
| EN | train | sentence | 0 | 0.7775 | 0.4571 | 0.9361 | 0.7812 | 0.6439 | 0.1842 |
| EN | train | sentence | 0.5 | 0.6754 | 0.2714 | 0.8221 | 0.5000 | 0.5519 | 0.0789 |
| EN | train | sentence | 1 | 0.6575 | 0.2429 | 0.7717 | 0.4062 | 0.5612 | 0.1053 |
| PT | train | compound | 0 | 0.8479 | 0.6562 | 0.8673 | 0.6842 | 0.8196 | 0.6154 |
| PT | train | compound | 0.5 | 0.6981 | 0.3438 | 0.7544 | 0.4737 | 0.6159 | 0.1538 |
| PT | train | compound | 1 | 0.6675 | 0.2812 | 0.7092 | 0.3684 | 0.6066 | 0.1538 |
| PT | train | sentence | 0 | 0.8249 | 0.5625 | 0.8161 | 0.5263 | 0.8377 | 0.6154 |
| PT | train | sentence | 0.5 | 0.7112 | 0.3438 | 0.7696 | 0.4737 | 0.6257 | 0.1538 |
| PT | train | sentence | 1 | 0.6741 | 0.2812 | 0.7112 | 0.3684 | 0.6199 | 0.1538 |
