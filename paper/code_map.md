# Codebase Feature Map

Quick reference for "where in the code is feature X implemented?". Use it
to jump straight to the relevant function during the demo or code review.

All line numbers refer to the current `main` branch.

---

## Pipeline phases

### Phase 0 — Baseline (cosine similarity)

| Feature | File | Lines |
|---|---|---|
| Single-item baseline ranking | `src/pipeline/baseline.py` | `rank_baseline` — L12 |
| Batched baseline from precomputed embeddings | `src/pipeline/baseline.py` | `rank_baseline_batch` — L118, `rank_baseline_from_embeddings` — L52 |
| Per-candidate baseline score export (CSV/TSV) | `src/pipeline/baseline.py` | `score_baseline_batch` — L145, `score_baseline_from_embeddings` — L70 |
| Fusion formula `x = α · cap + (1-α) · img` | `src/pipeline/baseline.py` | L34 (and similarly in `compute_projection_state`) |

### Phase 1 — Sense classification (LLM)

| Feature | File | Lines |
|---|---|---|
| Advanced single-step prompt (the one that gets ~94% on tune) | `src/pipeline/sense.py` | `classify_sense` — L139, `_SENSE_SINGLE_STEP_PROMPT_EN` — L53, `_SENSE_SINGLE_STEP_PROMPT_PT` — L82 |
| Dataset-aligned definitions block (gives PT +18 pp) | `src/pipeline/sense.py` | `_SENSE_DEFINITIONS_EN` — L30, `_SENSE_DEFINITIONS_PT` — L40 |
| Baseline (control) prompt | `src/pipeline/sense.py` | `classify_sense_baseline` — L172, `_BASELINE_SENSE_PROMPT_EN` — L69, `_BASELINE_SENSE_PROMPT_PT` — L98 |
| EN/PT routing | `src/pipeline/sense.py` | `_prompt_language` — L109, `get_sense_prompt_schemas` — L113 |

### Phase 2 — Paraphrase generation (LLM, idiomatic items only)

| Feature | File | Lines |
|---|---|---|
| Single-step paraphrase call | `src/pipeline/context.py` | `generate_context` — L39 |
| EN paraphrase prompt | `src/pipeline/context.py` | `_PARAPHRASE_PROMPT_EN` — L9 |
| PT paraphrase prompt | `src/pipeline/context.py` | `_PARAPHRASE_PROMPT_PT` — L18 |
| Skip-when-literal logic | `src/pipeline/context.py` | L62-63 inside `generate_context` |

### Phase 3 — Semantic axis (SigLIP)

| Feature | File | Lines |
|---|---|---|
| Build `v_lit`, `v_fig`, `u` | `src/pipeline/axis.py` | `build_semantic_axis` — L11 |
| Optional `return_anchors=True` (provides anchor pool to Phase 4) | `src/pipeline/axis.py` | L42-51 |

### Phase 4 — Projection + distractor elimination

| Feature | File | Lines |
|---|---|---|
| β-independent state (fused, projections, residuals, pairwise) | `src/pipeline/projection.py` | `compute_projection_state` — L12 |
| **anchor_max distractor** (default): `d_i = 1 - max_k cos(image_i, anchor_k)` | `src/pipeline/projection.py` | `pick_distractor_anchor_max` — L61 |
| **axis_residual distractor** (legacy): `d_i = β·r_i + (1-β)·m_i` | `src/pipeline/projection.py` | `pick_distractor_axis_residual_pairwise` — L55 |
| Mode dispatch | `src/pipeline/projection.py` | `compute_projections` — L72 |

### Phase 5 — LLM rank-1 refinement (only in `full`)

| Feature | File | Lines |
|---|---|---|
| Cluster + LLM picks rank-1 | `src/pipeline/ranking.py` | `rank_with_clustering` — L51 |
| Idiomatic prompt (paraphrase + figurative cues + captions) | `src/pipeline/ranking.py` | `_RANK1_PROMPT_IDIOMATIC` — L12 |
| Literal prompt (literal cues + captions) | `src/pipeline/ranking.py` | `_RANK1_PROMPT_LITERAL` — L33 |
| Final ranking when no LLM refinement | `src/pipeline/ranking.py` | `rank_by_projection` — L145 |

---

## Cross-cutting components

### SigLIP2 wrapper

| Feature | File | Lines |
|---|---|---|
| Encoder class | `src/models/encoder.py` | `SigLIP2Encoder` — L14 |
| Text encoding (batched, L2-normalised) | `src/models/encoder.py` | `encode_texts` — L36 |
| Image encoding | `src/models/encoder.py` | `encode_images` — L61, `encode_image_paths` — L79 |
| Lazy model + processor load | `src/models/encoder.py` | `_load` — L22 |

### LLM client

| Feature | File | Lines |
|---|---|---|
| OpenAI client wrapper | `src/models/llm.py` | `LLMClient` — L131 |
| JSON-returning generate | `src/models/llm.py` | `generate_json` — L291 |
| Plain-text generate | `src/models/llm.py` | `generate` — L212 |
| SQLite cache: schema | `src/models/llm.py` | `_ensure_cache_schema` — L18 |
| SQLite cache: key hash | `src/models/llm.py` | `_cache_key` — L62 |
| SQLite cache: get / set | `src/models/llm.py` | `_cache_get` — L85, `_cache_set` — L92 |
| Cache lookup before any LLM call | `src/models/llm.py` | `_lookup_cached` — L190 |

### Pipeline orchestrator

| Feature | File | Lines |
|---|---|---|
| `PipelineRunner` | `src/pipeline/runner.py` | L34 |
| Per-item ranking (chooses path based on ablation config) | `src/pipeline/runner.py` | `rank_item` — L114 |
| Reads Phase 1+2 from precomputed TSV OR calls LLM live | `src/pipeline/runner.py` | `_resolve_sense_and_paraphrase` — L102 |
| Warms SigLIP split cache once per pool | `src/pipeline/runner.py` | `_warm_split_cache` — L61 |
| Pulls cached embeddings per item | `src/pipeline/runner.py` | `_cache_slices` — L89 |
| Oracle distractor override | `src/pipeline/runner.py` | L114 — search "oracle" inside `rank_item` |

### Ablation configurations

| Config | Defined at |
|---|---|
| `baseline` (α=0, sentence query) | `src/config.py` L76 |
| `baseline_mix` (α=0.5, the "fusion hurts" reference row) | `src/config.py` L85 |
| `baseline_paraphrase` (paraphrase query, image-only) | `src/config.py` L94 |
| `axis_only` (Phases 0-3) | `src/config.py` L102 |
| `axis_distractor` (anchor_max distractor, **default Phase 4**) | `src/config.py` L109 |
| `axis_distractor_residual` (legacy β=1.0 residual) | `src/config.py` L119 |
| **`full`** (anchor_max + Phase 5 LLM) — **our reported config** | `src/config.py` L127 |
| `axis_distractor_oracle`, `full_oracle` (gold distractor upper bound) | `src/config.py` L135, L143 |

### Evaluation protocol pools

| Feature | File | Lines |
|---|---|---|
| `POOLS` dict (`tune`, `heldout`) | `src/data/loader.py` | L176 |
| `load_pool` helper | `src/data/loader.py` | `load_pool` — L185 |
| Per-split data loader | `src/data/loader.py` | `load_data` — L149 |
| Fuzzy compound-folder resolver (3 fallbacks) | `src/data/loader.py` | `_compound_folder_path` — L15 |

### Data → submission

| Feature | File | Lines |
|---|---|---|
| TSV row parsers (EN/PT + test schema) | `src/data/loader.py` | `_load_en_pt_row` — L86, `_load_test_row` — L120 |
| Submission TSV writer (CodaBench format) | `src/data/submission.py` | `write_submission` |
| Compound folder name normalisation | `src/data/loader.py` | `_compound_folder_path` — L15 |

### Metrics

| Feature | File | Lines |
|---|---|---|
| nDCG@5 with relevance `[3, 1, 0, 0, 0]` | `src/evaluation/metrics.py` | `ndcg_at_5` — L16 |
| Top-1 accuracy | `src/evaluation/metrics.py` | `top1_accuracy` — L37 |
| Combined pred-vs-gold evaluator | `src/evaluation/metrics.py` | `evaluate_predictions` — L42 |

### Caches

| Feature | File | Lines |
|---|---|---|
| Split-level SigLIP cache on disk | `src/pipeline/embedding_cache.py` | full file |
| LLM SQLite cache | `src/models/llm.py` | L18-128 |

---

## CLI commands → handler functions (`main.py`)

| Command | Function |
|---|---|
| `baseline` | `cmd_baseline` — L75 |
| `run` | `cmd_run` — L183 |
| `ablation` | `cmd_ablation` — L363 |
| `sweep-beta` | `cmd_sweep_beta` — L429 |
| `precompute` | `cmd_precompute` — L407 |
| `evaluate-sense` | `cmd_evaluate_sense` — L794 |
| `evaluate` | `cmd_evaluate` — L230 |
| `submit` | `cmd_submit` — L512 |
| `cache-embeddings` | `cmd_cache_embeddings` — L548 |

---

## Standalone helper scripts

| Script | Purpose |
|---|---|
| `scripts/precompute_test_languages.py` | Loops Phase 1+2 over every subfolder of `data/test/`, resumable. |
| `scripts/submit_all_ablations.py` | Runs `main.py submit` for each ablation, writes per-ablation subdirs. |
| `scripts/build_codabench_zips.py` | Renames `submission_<FullName>.tsv` to `submission_<ISO>.tsv` and writes flat zips. |
| `scripts/diagnose_pt_sense.py` | Prints PT sense-classifier mismatches for inspection. |
