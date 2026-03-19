# AdMIRe 2 — Implementation Plan

## Overview

We are building a zero-shot multimodal idiomaticity ranking system for **MWE-2026 AdMIRe 2, Subtask A**. Given a sentence containing a potentially idiomatic expression (PIE) and 5 candidate images, the system ranks images from best to worst depiction of the expression's meaning.

- **Training data:** English (70 PIEs) + Brazilian Portuguese (32 PIEs)
- **Evaluation:** Zero-shot across 15 languages
- **Runtime:** Google Colab with GPU (T4 16 GB+)

---

## Current Status

### Done

- [x] **Project scaffolding** — `src/` package structure, config dataclasses, `config.yaml`
- [x] **Data loading** — TSV parser that auto-detects EN (15 cols), PT (20 cols), and test (13 cols) schemas
- [x] **Data paths** — Registry mapping `(language, split)` → `(tsv_path, image_dir)` for all splits
- [x] **Submission writer** — Outputs prediction TSVs in the expected format
- [x] **Evaluation metrics** — nDCG@5 (relevance `[3,1,0,0,0]`) and top-1 accuracy
- [x] **SigLIP2 encoder** — Wrapper for `google/siglip2-so400m-patch14-384` with batched text/image encoding
- [x] **LLM client** — Gemini (primary) + OpenAI (fallback) with SQLite disk cache
- [x] **Pipeline phases 0–5** — Baseline, sense classification, paraphrase, semantic axis, projection + distractor detection, clustering + LLM refinement
- [x] **Pipeline runner** — Orchestrator that wires phases based on ablation config flags
- [x] **CLI** — `main.py` with subcommands: `baseline`, `run`, `evaluate`, `ablation`, `submit`
- [x] **Dependencies** — All packages added via `uv`

### To Do

- [ ] **End-to-end validation on Colab** — Run baseline on EN dev with GPU, verify metrics
- [ ] **Sense classification validation** — Check LLM accuracy against EN/PT ground truth `sentence_type` labels
- [ ] **Hyperparameter tuning** — Grid search α (caption/image fusion) and β (distractor detection) on EN dev
- [ ] **Ablation study** — Run all 4 configs on EN dev, compare nDCG@5 and top-1 accuracy
- [ ] **Full pipeline on test languages** — Run best config on all 15 zero-shot languages
- [ ] **Generate final submissions** — Produce submission TSVs for all test languages
- [ ] **Write paper sections** — Report results, ablation table, analysis

---

## Architecture

```
Input: sentence + 5 candidate images
         │
   ┌─────▼─────┐
   │  Phase 0   │  Baseline: cosine similarity (SigLIP2)
   │  (always)  │  sentence_emb vs fused(caption_emb, image_emb)
   └─────┬─────┘
         │  if use_semantic_axis:
   ┌─────▼─────┐
   │  Phase 1   │  LLM: classify sense (idiomatic/literal)
   │            │  + generate literal/figurative cues
   └─────┬─────┘
   ┌─────▼─────┐
   │  Phase 2   │  LLM: generate non-figurative paraphrase (if idiomatic)
   └─────┬─────┘
   ┌─────▼─────┐
   │  Phase 3   │  Build literal–figurative semantic axis
   │            │  from anchor embeddings (SigLIP2)
   └─────┬─────┘
         │  if use_distractor_detection:
   ┌─────▼─────┐
   │  Phase 4   │  Project candidates onto axis
   │            │  Detect distractor via residual + pairwise distance
   └─────┬─────┘
         │  if use_llm_refinement:
   ┌─────▼─────┐
   │  Phase 5   │  Cluster into literal/figurative groups
   │            │  LLM picks rank-1 from matching cluster
   └─────┬─────┘
         │
   ┌─────▼─────┐
   │   Output   │  Ranked list of 5 image filenames
   └───────────┘
```

## Ablation Configurations

| Config | Phases | Ranking Method |
|---|---|---|
| `baseline` | 0 only | Cosine similarity to sentence |
| `axis_only` | 0 → 1, 2, 3 | Project onto axis, rank by projection |
| `axis_distractor` | 0 → 1, 2, 3, 4 | Same + detect and demote distractor to rank 5 |
| `full` | 0 → 1, 2, 3, 4, 5 | Same + LLM rank-1 refinement in selected cluster |

---

## Key Design Decisions

1. **SigLIP2** (`google/siglip2-so400m-patch14-384`) — Best quality vision-language encoder that fits on Colab GPU
2. **English captions always used** — SigLIP2 is strongest in English; all test TSVs provide English captions
3. **No translation** — PIEs and sentences are used in their original language in LLM prompts
4. **LLM caching** — SQLite disk cache avoids repeat API calls during development
5. **Caption–image fusion** — `x_i = α·caption_emb + (1−α)·image_emb` (α tunable)
6. **All embeddings L2-normalized** — Cosine similarity = dot product
