# Technical Overview

This document explains the current codebase at the implementation level.
It is intended for teammates and for future LLM-assisted work.

## 1. Project Goal

The repository implements a system for AdMIRe 2 Subtask A:

- input: a context sentence containing a potentially idiomatic expression (PIE)
- candidates: 5 images, each with a machine-generated caption
- output: a ranking of the 5 image filenames from best to worst

The project currently supports:
- a SigLIP baseline
- a paraphrase-conditioned SigLIP baseline
- a multi-phase pipeline with LLM-assisted sense analysis
- evaluation on labeled EN/PT splits
- submission generation for multilingual test sets

## 2. High-Level Flow

There are two main execution modes:

1. Baseline only
- encode text query with SigLIP
- encode candidate captions and images with SigLIP
- fuse caption/image embeddings
- rank by cosine similarity

2. Full pipeline
- Phase 1: classify whether the PIE is literal or idiomatic
- Phase 2: generate a contextual paraphrase if needed
- Phase 3: build a literal-to-figurative semantic axis
- Phase 4: project candidates onto that axis and optionally detect distractors
- Phase 5: optionally refine top ranking with LLM

## 3. Main Files

### CLI and Configuration

- `main.py`
  Main CLI entry point. All commands are registered here.

- `src/config.py`
  Dataclasses for:
  - `DataConfig`
  - `ModelConfig`
  - `PipelineConfig`
  - `Config`

### Data Layer

- `src/data/paths.py`
  Maps `(language, split)` to:
  - TSV file path
  - image root directory

- `src/data/loader.py`
  Parses TSV rows into typed `DataItem` objects and resolves image paths.

- `src/data/submission.py`
  Writes ranked predictions back into submission TSV format.

### Models

- `src/models/encoder.py`
  SigLIP2 wrapper for text/image embedding.

- `src/models/llm.py`
  Gemini/OpenAI client with persistent SQLite cache and JSONL log.

### Pipeline

- `src/pipeline/baseline.py`
  Baseline ranking logic.

- `src/pipeline/sense.py`
  Prompt definitions and sense classification helpers.

- `src/pipeline/context.py`
  Generates a paraphrase for idiomatic uses.

- `src/pipeline/axis.py`
  Builds literal and figurative centroids and the semantic axis.

- `src/pipeline/projection.py`
  Projects candidates onto the axis and computes distractor score.

- `src/pipeline/ranking.py`
  Handles clustering and final ranking logic.

- `src/pipeline/runner.py`
  Orchestrates all phases according to pipeline config.

- `src/pipeline/precompute.py`
  Runs phases 1–2 in advance and saves outputs to TSV.

- `src/pipeline/embedding_cache.py`
  Split-level SigLIP cache used mainly by baseline experiments.

- `scripts/summarize_baseline_outputs.py`
  Generates CSV/Markdown summary tables from baseline score TSVs in `outputs/`.

### Evaluation

- `src/evaluation/metrics.py`
  Implements:
  - `nDCG@5`
  - `top1_accuracy`

## 4. Current CLI Commands

Defined in `main.py`:

- `baseline`
- `run`
- `evaluate`
- `evaluate-sense`
- `ablation`
- `precompute`
- `cache-embeddings`
- `cache-paraphrase-embeddings`
- `submit`

## 5. Data Model

The central record type is `DataItem` from `src/data/loader.py`.

Each item contains:
- `compound`
- `sentence`
- `candidates`
- `subset`
- `sentence_type`
- `expected_order`
- `language`
- `split`

Each candidate is a `CandidateImage` with:
- `name`
- `caption`
- `caption_pt`
- `image_path`

## 6. Data Loading Details

### EN/PT labeled splits

EN/PT `SubtaskA` TSVs include labels:
- `sentence_type`
- `expected_order`

These splits are used for:
- experiments
- evaluation
- prompt comparison

### Multilingual `data/test`

These TSVs are blind-style input files for final evaluation.
They contain empty `expected_order` fields in practice.

### Folder Resolution

`src/data/loader.py` has custom folder resolution logic because the dataset is inconsistent:

- some folders use apostrophes directly
- some folders replace apostrophes with `_`

The loader now:
1. tries exact compound name
2. falls back to underscore-normalized name

This fixed errors such as:
- `ko'zini moshdek ochmoq`
- `dog_s dinner`

## 7. Baseline Implementation

Implemented in `src/pipeline/baseline.py`.

Baseline score:

```text
query_emb = sentence_emb or compound_emb
candidate_emb = normalize(alpha * caption_emb + (1 - alpha) * image_emb)
score = cosine(query_emb, candidate_emb)
```

### Baseline knobs

- `alpha`
  - `0` = image-only
  - `1` = caption-only

- `baseline_query_mode`
  - `sentence`
  - `compound`
  - `paraphrase`

When `baseline_query_mode=paraphrase`, the query text is an LLM-generated paraphrased sentence rather than the raw sentence or the compound alone.

### Current experimental observation

The team observed that `alpha=0` performed best in baseline trials so far.

## 8. Sense Classification

Implemented in `src/pipeline/sense.py`.

There are three prompt styles in the codebase now:

### 1. Baseline sense prompt

Minimal classification only:
- input: `compound`, `sentence`
- output: `sense`

### 2. Advanced `single_step`

Single call asking for:
- `sense`
- `literal_exemplars`
- `literal_cues`
- `figurative_cues`

### 3. Advanced `two_step`

Two calls:

1. Scaffold call
- produces:
  - `literal_exemplars`
  - `literal_cues`
  - `figurative_cues`

2. Decision call
- consumes the scaffold
- outputs final `sense`

This was introduced to reduce the model’s tendency to immediately decide “idiomatic” before considering literal interpretation.

### Sense mode selection

The current pipeline supports:
- `single_step`
- `two_step`

Configured via:
- `pipeline.sense_mode`
- or CLI flags where available

Prompt instructions are now language-aware:
- English items use English prompts
- Portuguese items use Portuguese prompts

## 9. Context / Paraphrase Phase

Implemented in `src/pipeline/context.py`.

Logic:
- if predicted sense is `literal`, keep the original sentence
- if predicted sense is `idiomatic`, ask the LLM for a non-figurative paraphrase of the sentence

Paraphrase modes:

### `single_step`
- directly rewrite the sentence in one call

### `two_step`
- first fill a blanked version of the sentence with a short literal phrase
- then rewrite the full sentence using that extracted meaning

This output becomes the figurative-side anchor text for axis construction.

## 10. Semantic Axis Phase

Implemented in `src/pipeline/axis.py`.

Inputs:
- literal exemplars
- literal cues
- figurative cues
- paraphrase/context text

Outputs:
- `v_lit`: literal centroid
- `v_fig`: figurative centroid
- `u`: normalized axis direction from literal to figurative

This is a text-only semantic axis built in SigLIP embedding space.

## 11. Projection and Distractor Detection

Implemented in `src/pipeline/projection.py`.

For each candidate:
- compute fused image+caption embedding
- project onto semantic axis
- optionally compute distractor score

Distractor score combines:
- off-axis residual
- pairwise dissimilarity

Weighted by:
- `beta`

## 12. Final Ranking Logic

Implemented in `src/pipeline/ranking.py`.

Two main ranking modes:

### Simple projection ranking
- used when no LLM refinement is enabled
- higher projection is better for idiomatic
- lower projection is better for literal

### Cluster + refine
- remove distractor
- split remaining candidates into literal/figurative clusters
- select cluster based on predicted sense
- optionally ask LLM to choose rank-1 between top two candidates in the selected cluster

## 13. Runner Orchestration

Implemented in `src/pipeline/runner.py`.

The runner chooses the path based on `PipelineConfig`.

Important behavior:
- if `use_semantic_axis=False`, it runs baseline only
- if precomputed LLM outputs are provided, it loads them instead of calling APIs
- otherwise it calls the LLM live

## 14. LLM Caching

Implemented in `src/models/llm.py`.

There are two persistence layers for LLM responses:

### SQLite DB

Stored in:
- `.llm_cache.db`

Columns include:
- `key`
- `cache_name`
- `provider`
- `model`
- `temperature`
- `prompt`
- `raw_response`
- `parsed_response`
- `response_format`
- `created_at`

### Human-readable JSONL log

Stored in:
- `llm_cache_log.jsonl`

Each line is one cache record as JSON.
This makes it easy to inspect prompts/responses manually without opening SQLite.

### Cache key logic

The cache key depends on:
- prompt
- cache name
- provider
- model
- temperature
- response format

This prevents accidental cache reuse across different model settings.

## 15. LLM Provider Selection

Configured in `ModelConfig`:
- `primary_llm`
- `gemini_model`
- `openai_model`
- `temperature`
- `openai_reasoning_effort`

Behavior:
- chosen primary provider is tried first
- if unavailable or failing, fallback provider is tried

Current `config.yaml` defaults are set to:
- `primary_llm: openai`
- `openai_model: gpt-5.2`
- `openai_reasoning_effort: none`
- `gemini_model: gemini-3-flash-preview`
- `temperature: 0.0`

## 16. SigLIP Embedding Cache

Implemented in `src/pipeline/embedding_cache.py`.

This is a split-level cache, not a per-sample micro-cache.

Stored under:
- `.embedding_cache/<model_slug>/<language>_<split>/`

Files:
- `sentence.pt`
- `compound.pt`
- `captions.pt`
- `images.pt`
- `meta.json`

This is used mainly for baseline experiments and reduces repeated SigLIP work.

There is also a separate paraphrase-query cache:
- `.paraphrase_embedding_cache/<model_slug>/<language>_<split>/`

Files:
- `paraphrase.pt`
- `paraphrase_meta.json`

Important:
- earlier versions used a per-entry file cache and produced huge caches
- that logic was removed
- the current design should be kept

## 17. Metrics

Implemented in `src/evaluation/metrics.py`.

Current metrics:
- `nDCG@5`
- `top1_accuracy`

Used by:
- `baseline`
- `evaluate`
- `ablation`

## 18. Recommended Experimental Workflow

For future work, the safest order is:

1. use `EN/dev` for core model/prompt decisions
2. optionally check `PT/dev`
3. freeze the best settings
4. run `EN/test` / `PT/test` / `xeval` as later checks
5. use multilingual `data/test` only at the end

Also see:
- `evaluation_protocol.md`

## 19. Colab Notes

If running on Colab:

- copy `data/` to local Colab disk instead of reading directly from Drive symlinks
- if cache format changes, delete `.embedding_cache/` and rebuild it
- do not commit cache zips or generated outputs to git

## 20. Important Current Branch State

Recent work added:
- sense evaluation command
- prompt variants (`baseline`, `single_step`, `two_step`)
- baseline `query-mode sentence|compound|paraphrase`
- paraphrase `single_step|two_step`
- `cache-paraphrase-embeddings`
- stronger LLM caching/logging
- split-level SigLIP cache cleanup
- baseline summary/report script

So if continuing from this codebase, likely next experiments are:
- `evaluate-sense` on `EN/dev` and `PT/dev`
- baseline `sentence` vs `compound` query comparison on `EN/dev`
- then full-pipeline ablations with the chosen sense mode

## 21. Suggested Commands For Continuation

Warm cache:

```bash
uv run python main.py cache-embeddings --language EN --split dev --batch-size 32
```

Sense comparison:

```bash
uv run python main.py evaluate-sense --language EN --split dev --sense-mode single_step
uv run python main.py evaluate-sense --language EN --split dev --sense-mode two_step
```

Baseline query comparison:

```bash
uv run python main.py baseline --language EN --split dev --alpha 0 --query-mode sentence
uv run python main.py baseline --language EN --split dev --alpha 0 --query-mode compound
uv run python main.py baseline --language EN --split dev --alpha 0 --query-mode paraphrase --sense-mode single_step --paraphrase-mode single_step --precomputed llm_outputs/EN_dev_para1.tsv
```

Paraphrase cache warmup:

```bash
uv run python main.py cache-paraphrase-embeddings --language EN --split dev --sense-mode single_step --paraphrase-mode two_step --precomputed llm_outputs/EN_dev_para2.tsv
```

Full pipeline:

```bash
uv run python main.py run --ablation full --language EN --split dev --sense-mode two_step
```
