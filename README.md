# AdMIRe 2 — Multimodal Idiomaticity Ranking

**Team Hedgehogs** | YZV405E 2025–26 | SemEval-2025 Task 1

This repository implements a multimodal ranking system for AdMIRe 2 Subtask A.
Given a context sentence containing a potentially idiomatic expression (PIE) and 5 candidate images, the system ranks the images from best to worst.

Training data is available only for English (`EN`) and Brazilian Portuguese (`PT`).
The multilingual `data/test/` set should be treated as final blind-style zero-shot evaluation only.

See also:
- [plan.md](plan.md)
- [evaluation_protocol.md](evaluation_protocol.md)

## Current Status

Implemented:
- SigLIP2 baseline with image+caption fusion
- Split-level SigLIP embedding cache
- Separate paraphrase-query SigLIP embedding cache
- LLM sense classification evaluation
- Two advanced sense modes:
  - `single_step`
  - `two_step`
- Two paraphrase modes:
  - `single_step`
  - `two_step`
- Paraphrase-conditioned baseline query mode
- Full pipeline phases 0–5
- Submission generation for multilingual test languages

Observed so far:
- On baseline experiments, `alpha=0` (image-only) performed best among the tested baseline fusion values.
- Sense classification experiments currently compare:
  - `baseline` prompt
  - `single_step` advanced prompt
  - `two_step` advanced prompt

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for package management with Python 3.12.

```bash
# Install uv (macOS/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and sync
git clone https://github.com/itu-itis23-tuncs23/YZV405E_2526_Hedgehogs.git
cd YZV405E_2526_Hedgehogs
uv sync
```

## Environment Variables

For any LLM-based stage, set at least one API key:

```bash
export GEMINI_API_KEY="your-key"
export OPENAI_API_KEY="your-key"
```

Current defaults in [config.yaml](config.yaml):
- `primary_llm: openai`
- `openai_model: gpt-5.2`
- `openai_reasoning_effort: none`
- `gemini_model: gemini-3-flash-preview`
- `temperature: 0.0`

## Data Layout

Data is not committed to git.

```text
data/
├── SubtaskA/
│   ├── EN/
│   │   ├── Train
│   │   ├── Dev (Labelled)
│   │   ├── Test (Labelled)
│   │   └── Extended Evaluation (Labelled)
│   └── PT/
│       ├── Train
│       ├── Dev (Labelled)
│       ├── Test (Labelled)
│       └── Extended Evaluation (Labelled)
└── test/
    ├── admire_file/          # multilingual submission TSVs
    ├── Chinese/
    ├── Turkish/
    └── ...
```

Important:
- `SubtaskA` is labeled and should be used for development/evaluation.
- `data/test` is the multilingual blind-style set and should not be used for tuning.
- `xeval` is not a fully unseen-concept split; it uses the same PIE inventory with different contexts/images.

## Main Commands

All commands use:

```bash
uv run python main.py <command>
```

This means you should normally run project commands through `uv run`, for example:

```bash
uv run python main.py baseline --language EN --split dev
```

If dependencies are updated later:

```bash
uv sync
```

### 1. Warm SigLIP Cache

Cache a single split:

```bash
uv run python main.py cache-embeddings --language EN --split dev --batch-size 32
```

Cache everything:

```bash
uv run python main.py cache-embeddings --all --batch-size 32
```

This writes split-level caches under `.embedding_cache/`.

### 2. Baseline Ranking

Default baseline uses:
- SigLIP cosine similarity
- query text = full sentence
- candidate = fused caption/image embedding

Examples:

```bash
uv run python main.py baseline --language EN --split dev --alpha 0
uv run python main.py baseline --language EN --split dev --alpha 0.5
uv run python main.py baseline --language EN --split dev --alpha 1
```

Meaning of `alpha`:
- `0` = image-only
- `0.5` = equal fusion
- `1` = caption-only

You can also switch the baseline query text:

```bash
uv run python main.py baseline --language EN --split dev --alpha 0 --query-mode sentence
uv run python main.py baseline --language EN --split dev --alpha 0 --query-mode compound
uv run python main.py baseline --language EN --split dev --alpha 0 --query-mode paraphrase --sense-mode single_step --paraphrase-mode two_step --precomputed llm_outputs/EN_dev.tsv
```

Meaning of `query-mode`:
- `sentence` = use full context sentence as the query text
- `compound` = use only the PIE string as the query text
- `paraphrase` = use the LLM-generated paraphrased sentence as the query text

Baseline `--output` now writes a candidate-level score TSV, not a submission-style ranking file.

### 3. Sense Classification Evaluation

Compare the minimal baseline prompt against an advanced prompt:

```bash
uv run python main.py evaluate-sense --language EN --split dev --sense-mode single_step
uv run python main.py evaluate-sense --language EN --split dev --sense-mode two_step
```

Sense modes:
- `single_step` = one advanced prompt call
- `two_step` = literal-first scaffold call + final decision call

Verbose output:

```bash
uv run python main.py evaluate-sense --language EN --split dev --sense-mode two_step --verbose
```

### 4. Full Pipeline

```bash
uv run python main.py run --ablation full --language EN --split dev --sense-mode two_step
uv run python main.py run --ablation axis_distractor --language EN --split dev --sense-mode single_step
```

Ablations:
- `baseline`
- `axis_only`
- `axis_distractor`
- `full`

### 5. Compare All Ablations

```bash
uv run python main.py ablation --language EN --split dev --sense-mode two_step
```

### 6. Precompute LLM Outputs

```bash
uv run python main.py precompute --language EN --split dev --output llm_outputs/EN_dev.tsv
```

Paraphrase mode can also be selected explicitly:

```bash
uv run python main.py precompute --language EN --split dev --paraphrase-mode single_step --output llm_outputs/EN_dev_para1.tsv
uv run python main.py precompute --language EN --split dev --paraphrase-mode two_step --output llm_outputs/EN_dev_para2.tsv
```

### 7. Warm Paraphrase Query Cache

```bash
uv run python main.py cache-paraphrase-embeddings --language EN --split dev --sense-mode single_step --paraphrase-mode two_step --precomputed llm_outputs/EN_dev_para2.tsv
```

This writes paraphrase-query caches under `.paraphrase_embedding_cache/`.

### 8. Generate Submissions

```bash
uv run python main.py submit --ablation full --sense-mode two_step --output-dir submissions/
```

## LLM Caching

LLM calls are cached in:
- `.llm_cache.db`
- `llm_cache_log.jsonl`

The cache stores:
- prompt
- raw response
- parsed response
- provider
- model
- temperature
- response format
- timestamp

This is meant to prevent repeated API spending during prompt experiments.

Prompts are language-aware:
- EN examples use English prompt instructions
- PT examples use Portuguese prompt instructions

## Prompt Variants

### Sense Baseline Prompt

The baseline prompt only asks for:
- `sense`

### Sense Advanced `single_step`

One call that asks for:
- `sense`
- `literal_exemplars`
- `literal_cues`
- `figurative_cues`

### Sense Advanced `two_step`

Two calls:
1. literal/figurative scaffold
2. final `sense` decision using that scaffold

### Paraphrase Modes

- `single_step` = directly rewrite the sentence non-figuratively
- `two_step` = first fill a blank with the literal meaning, then rewrite the sentence using that meaning

Literal sentences are not paraphrased; the original sentence is kept as-is.

## Reporting Helpers

Baseline score TSVs can be summarized into report-ready Markdown/CSV with:

```bash
python scripts/summarize_baseline_outputs.py
```

This produces:
- `outputs/baseline_summary.csv`
- `outputs/baseline_summary.md`
- `outputs/report_baseline_table.md`

## Recommended Workflow

If continuing experiments from the current codebase, use this order:

1. Warm the split cache you need.
2. Run baseline experiments on `EN/dev`.
3. Compare `query-mode sentence` vs `query-mode compound`.
4. Compare `evaluate-sense` results on `EN/dev`.
5. Optionally repeat on `PT/dev`.
6. Freeze the best settings.
7. Run full pipeline ablations on `EN/dev`.
8. Only after that, run held-out checks and multilingual submission generation.

## Recommended Splits

Use:
- `EN/train`, `PT/train` for development
- `EN/dev`, `PT/dev` for prompt/model selection
- `EN/test`, `PT/test` for later held-out checks
- `EN/xeval`, `PT/xeval` for extra robustness analysis
- `data/test` only for final multilingual evaluation

## Project Structure

```text
src/
├── config.py
├── data/
│   ├── loader.py
│   ├── paths.py
│   └── submission.py
├── evaluation/
│   └── metrics.py
├── models/
│   ├── encoder.py
│   └── llm.py
└── pipeline/
    ├── axis.py
    ├── baseline.py
    ├── context.py
    ├── embedding_cache.py
    ├── precompute.py
    ├── projection.py
    ├── ranking.py
    ├── runner.py
    └── sense.py
main.py
config.yaml
README.md
evaluation_protocol.md
plan.md
```

## Notes For Colab

- Prefer copying `data/` to local Colab disk instead of reading directly from Google Drive symlinks.
- If cache format changes, delete `.embedding_cache/` and rebuild it.
- Do not commit cache zips or generated artifacts to git.

## Adding Dependencies

```bash
uv add <package>
uv sync
uv run pytest
```

After adding dependencies, commit both `pyproject.toml` and `uv.lock`.
