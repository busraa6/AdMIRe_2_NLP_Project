# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

SemEval-2025 Task 1: AdMIRe 2 — a multimodal idiomaticity representation task. The goal is to rank candidate items (images or text captions) based on how well they depict the meaning of potentially idiomatic expressions (PIEs) in context sentences. Two tracks: image ranking (Subtask A) and text caption ranking (text-only track). Evaluation spans 15 zero-shot languages; training data is English and Brazilian Portuguese only.

## Build & Run

This project uses **uv** (Astral) for package management with Python 3.12.

```bash
uv sync                                          # Install/sync dependencies
uv run python main.py baseline --language EN --split dev  # Run baseline
uv run python main.py run --ablation full --language EN --split dev  # Full pipeline
uv run python main.py ablation --language EN --split dev  # Compare all configs
uv run python main.py submit --ablation full --output-dir submissions/  # Generate submissions
uv run pytest                                     # Run tests
```

Requires `GEMINI_API_KEY` or `OPENAI_API_KEY` env vars for Phases 1–5.

## Data Layout

- `data/SubtaskA/EN/` — English train/dev/test/extended-eval sets (TSV + image folders)
- `data/SubtaskA/PT/` — Brazilian Portuguese train/dev/test/extended-eval sets
- `data/test/` — Zero-shot test sets for 15 target languages
- Data is ~4.5 GB, gitignored. TSV schemas differ by language:
  - EN: 15 columns (compound, subset, sentence_type, sentence, expected_order, 5×(name, caption))
  - PT: 20 columns (same + 5× caption_pt)
  - Test: 13 columns (compound, sentence, expected_order[empty], 5×(name, caption))
- Images in subfolders named after compounds (e.g., `elbow grease/`) with 5 PNGs each

## Code Layout

- `src/config.py` — Config dataclasses, `ABLATION_CONFIGS` dict
- `src/data/` — Data loading (`loader.py`), path resolution (`paths.py`), submission output (`submission.py`)
- `src/models/encoder.py` — SigLIP2 wrapper (lazy load, batched, L2-normalized)
- `src/models/llm.py` — Gemini primary + OpenAI fallback + SQLite disk cache
- `src/pipeline/` — Phases 0–5 (baseline, sense, context, axis, projection, ranking) + `runner.py` orchestrator
- `src/evaluation/metrics.py` — nDCG@5 with relevance [3,1,0,0,0], top-1 accuracy
- `main.py` — CLI with subcommands: baseline, run, evaluate, ablation, submit

## Key Rules

- **Never translate PIEs or sentences to English** in LLM prompts. Use original language as-is.
- All SigLIP2 embeddings are L2-normalized (cosine sim = dot product).
- LLM responses are cached in `.llm_cache.db` (SQLite) to avoid repeat API calls.
- Images are loaded lazily/on-demand, not preloaded.
- English captions are always used for SigLIP2 encoding (strongest in English).

## Task Details

- **Input:** A context sentence containing a PIE + 5 candidate images (or captions)
- **Output:** Ranking of the 5 candidates from best to worst depiction of expression meaning
- **Image spectrum:** Strongly figurative → Strongly literal → Semantically unrelated distractor
- **Training compounds:** ~70 EN + ~32 PT PIEs; test includes 15 additional languages (~60 PIEs each)
