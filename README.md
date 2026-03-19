# AdMIRe 2 — Multimodal Idiomaticity Ranking

**Team Hedgehogs** | YZV405E 2025–26 | SemEval-2025 Task 1

Rank 5 candidate images by how well they depict the meaning of a potentially idiomatic expression (PIE) in context. Zero-shot evaluation across 15 languages; training data in English and Brazilian Portuguese only.

See [plan.md](plan.md) for the full implementation plan and current progress.

---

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

### Environment Variables

For the full pipeline (Phases 1–5), set at least one LLM API key:

```bash
export GEMINI_API_KEY="your-key"   # Primary (Gemini)
export OPENAI_API_KEY="your-key"   # Fallback (OpenAI)
```

### Data

Data is **not committed to git** (~4.5 GB). Place it under `data/` with this structure:

```
data/
├── SubtaskA/
│   ├── EN/   (train/dev/test/xeval splits with TSV + image folders)
│   └── PT/   (same structure, includes Portuguese captions)
└── test/
    ├── admire_file/   (submission TSVs for 15 languages)
    ├── Chinese/       (image folders per compound)
    ├── Turkish/
    └── ...
```

---

## Commands

All commands are run via `uv run python main.py <command>`.

### `baseline` — Cosine Similarity Baseline (Phase 0)

```bash
uv run python main.py baseline --language EN --split dev
uv run python main.py baseline --language PT --split train --output predictions.tsv
```

### `run` — Run Pipeline with Ablation Config

```bash
# Available configs: baseline, axis_only, axis_distractor, full
uv run python main.py run --ablation full --language EN --split dev
uv run python main.py run --ablation axis_distractor --language EN --split dev --output preds.tsv
```

### `evaluate` — Compute Metrics

```bash
uv run python main.py evaluate --language EN --split dev
uv run python main.py evaluate --language EN --split dev --predictions preds.tsv --verbose
```

### `ablation` — Compare All 4 Configs

```bash
uv run python main.py ablation --language EN --split dev
```

Outputs a table comparing nDCG@5 and top-1 accuracy across all ablation configurations.

### `submit` — Generate Submission TSVs

```bash
uv run python main.py submit --ablation full --output-dir submissions/
```

Generates submission files for all 15 test languages.

---

## Project Structure

```
src/
├── config.py              # Config dataclasses + ablation presets
├── data/
│   ├── paths.py           # (language, split) → file paths
│   ├── loader.py          # TSV parser → DataItem objects
│   └── submission.py      # Write prediction TSVs
├── models/
│   ├── encoder.py         # SigLIP2 vision-language encoder
│   └── llm.py             # Gemini/OpenAI client with disk cache
├── pipeline/
│   ├── baseline.py        # Phase 0: cosine similarity
│   ├── sense.py           # Phase 1: sense classification + cues
│   ├── context.py         # Phase 2: paraphrase generation
│   ├── axis.py            # Phase 3: semantic axis construction
│   ├── projection.py      # Phase 4: projection + distractor detection
│   ├── ranking.py         # Phase 5: clustering + LLM refinement
│   └── runner.py          # Pipeline orchestrator
├── evaluation/
│   └── metrics.py         # nDCG@5, top-1 accuracy
main.py                    # CLI entry point
config.yaml                # Default hyperparameters
plan.md                    # Implementation plan & progress
```

---

## Adding Dependencies

```bash
uv add <package>       # Adds and updates pyproject.toml + uv.lock
uv sync                # Restores environment from lockfile
uv run pytest          # Run tests
```

After adding a dependency, commit both `pyproject.toml` and `uv.lock`.
