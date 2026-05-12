# Technical Overview

This document explains the AdMIRe 2 pipeline at the implementation
level. Intended for teammates and reviewers.

## 1. Project goal

The repository implements a system for AdMIRe 2 Subtask A (Images &
Text track):

- **Input:** a context sentence containing a potentially idiomatic
  expression (PIE).
- **Candidates:** 5 images, each with a machine-generated caption.
- **Output:** a ranking of the 5 image filenames from best to worst
  depiction of the PIE's intended meaning in context.

The pipeline is **fully zero-shot per language** — no fine-tuning. It
combines a frozen vision-language encoder (SigLIP2) with an LLM
(OpenAI gpt-5.2, reasoning effort `none`) used for sense
disambiguation, paraphrase generation, and an optional rank-1
refinement step.

## 2. High-level pipeline

Six phases. Phases are conditionally executed by the runner based on
the active ablation config.

```
Phase 0 — Baseline:
    cosine similarity between a query embedding and a fused candidate
    embedding x_i = α·caption_emb + (1-α)·image_emb.  α=0 wins on all
    slices.

Phase 1 — Sense classification (LLM):
    classify the PIE in context as "idiomatic" or "literal" and emit
    literal exemplars, literal cues, figurative cues. Uses the
    dataset-aligned advanced prompt with a definitions block.

Phase 2 — Paraphrase (LLM):
    if idiomatic, rewrite the sentence with the PIE replaced by its
    conventional meaning. If literal, return the sentence unchanged.

Phase 3 — Semantic axis (SigLIP):
    v_lit = mean SigLIP_text([compound, *literal_exemplars, *literal_cues])
    v_fig = mean SigLIP_text([paraphrase, *figurative_cues])
    u     = normalize(v_fig - v_lit)

Phase 4 — Projection + distractor detection (SigLIP):
    t_i = ⟨x_i - v_lit, u⟩                       (axis projection)
    Distractor selection — two modes:
      • anchor_max  (default):  d_i = 1 - max_k cos(image_i, anchor_k)
                                anchors = compound + paraphrase + cues + exemplars
      • axis_residual (legacy):  d_i = β·r_i + (1-β)·m_i,  β=1.0
    Candidate with max d_i is forced to rank 5.

Phase 5 — Rank-1 refinement (LLM, optional):
    Of the remaining 4 candidates, take the 2 from the cluster matching
    the predicted sense (top-2 by t_i for idiomatic, bottom-2 for literal).
    Ask the LLM to choose rank-1 between them, given paraphrase + cues +
    captions. Other ranks fall out from projection ordering.
```

## 3. Repository layout

```
YZV405E_2526_Hedgehogs/
├── main.py                        # CLI entry point
├── config.yaml                    # default config
├── src/
│   ├── config.py                  # Config dataclasses + ABLATION_CONFIGS dict
│   ├── data/
│   │   ├── loader.py              # TSV → DataItem, image path resolution, POOLS
│   │   ├── paths.py               # (language, split) → TSV / image-dir mapping
│   │   └── submission.py          # writes predictions in the platform format
│   ├── models/
│   │   ├── encoder.py             # SigLIP2 wrapper (lazy load, batched, L2-normalised)
│   │   └── llm.py                 # OpenAI client + SQLite persistent cache
│   ├── pipeline/
│   │   ├── baseline.py            # Phase 0
│   │   ├── sense.py               # Phase 1 (classify_sense)
│   │   ├── context.py             # Phase 2 (generate_context)
│   │   ├── axis.py                # Phase 3 (build_semantic_axis)
│   │   ├── projection.py          # Phase 4 (compute_projections + distractor pickers)
│   │   ├── ranking.py             # Phase 5 (rank_with_clustering, rank_by_projection)
│   │   ├── runner.py              # orchestrates phases per ablation
│   │   ├── precompute.py          # batch-runs Phases 1+2 to a TSV
│   │   └── embedding_cache.py     # split-level SigLIP cache on disk
│   └── evaluation/
│       └── metrics.py             # nDCG@5 (relevance [3,1,0,0,0]), top-1 accuracy
├── scripts/
│   ├── precompute_test_languages.py   # loops Phase 1+2 over the 15 test langs
│   ├── submit_all_ablations.py        # runs `submit` for every interesting config
│   ├── diagnose_pt_sense.py           # prints PT sense mismatches for inspection
│   └── summarize_baseline_outputs.py  # generates CSV/MD summaries
└── data/                          # 4.5 GB, gitignored
    ├── SubtaskA/{EN,PT}/...       # labelled splits
    └── test/{15 languages}/...    # zero-shot test data
```

## 4. CLI commands (defined in `main.py`)

| Command | What it does |
|---|---|
| `baseline` | Run Phase 0 only on a single split. |
| `run` | Run a chosen ablation on a single split or a pool. |
| `ablation` | Run all configs in `ABLATION_CONFIGS` and print a per-slice comparison table (Total / EN / PT / Idiomatic / Literal). |
| `sweep-beta` | Fast β sweep — encodes per-item axis state once and reapplies different β values. |
| `precompute` | Run Phases 1+2 on a split or pool, dump prompts/responses to a human-readable TSV. |
| `evaluate` | Compute metrics from an existing prediction TSV. |
| `evaluate-sense` | Compare baseline-vs-advanced sense prompts; produces a per-slice report with confusion matrices and the full mismatch tables. |
| `submit` | Generate per-language submission TSVs from `data/test/` for a chosen ablation. |
| `cache-embeddings` | Pre-populate the split-level SigLIP cache. |
| `cache-paraphrase-embeddings` | Pre-populate the paraphrase-query SigLIP cache. |

All split-aware commands accept `--pool {tune,heldout}` to operate on
the EN+PT pools defined in `src/data/loader.py::POOLS` (see
`evaluation_protocol.md`).

## 5. Data model

The central record is `DataItem` from `src/data/loader.py`:

```python
@dataclass
class DataItem:
    compound: str
    sentence: str
    candidates: list[CandidateImage]   # 5 candidates
    subset: str | None
    sentence_type: str | None          # "idiomatic" | "literal" (gold)
    expected_order: list[str] | None   # gold ranking (None on test data)
    language: str
    split: str
```

Each candidate is a `CandidateImage`:
```python
@dataclass
class CandidateImage:
    name: str            # image filename
    caption: str         # English machine-generated caption
    caption_pt: str | None
    image_path: Path
```

`POOLS` in `loader.py` defines the named pools (`tune`, `heldout`) used
by the evaluation protocol.

## 6. Ablation configurations

Defined in `src/config.py::ABLATION_CONFIGS`:

| Name | α | Query | Axis | Distractor | LLM refine | Notes |
|---|---:|---|---|---|---|---|
| `baseline` | 0.0 | sentence | – | – | – | Image-only cosine to sentence text. |
| `baseline_mix` | 0.5 | sentence | – | – | – | 50/50 caption-image fusion (the "fusion hurts" reference row). |
| `baseline_paraphrase` | 0.0 | paraphrase | – | – | – | α=0, query = Phase 2 paraphrase if idiomatic else sentence. |
| `axis_only` | 0.0 | — | ✓ | – | – | + Phase 3 axis projection ranking. |
| `axis_distractor` | 0.0 | — | ✓ | anchor_max | – | + Phase 4 with anchor-based distractor (default). |
| `axis_distractor_residual` | 0.0 | — | ✓ | axis_residual β=1.0 | – | Legacy comparison: orthogonal-residual-only Phase 4. |
| `full` | 0.0 | — | ✓ | anchor_max | ✓ | + Phase 5 LLM rank-1 refinement. Best-performing config. |
| `axis_distractor_oracle` | 0.0 | — | ✓ | gold | – | Upper bound: distractor forced to gold rank-5. |
| `full_oracle` | 0.0 | — | ✓ | gold | ✓ | Upper bound for `full`. |

α and β can be overridden at the CLI level via `--alpha` / `--beta`.

## 7. Sense classification (Phase 1)

`src/pipeline/sense.py` defines two prompt families per language (EN
and PT):

- **Baseline (control):** minimal `_BASELINE_SENSE_PROMPT_{EN,PT}` —
  just *"is this used idiomatically or literally?"*. No examples, no
  cues. Used only by `evaluate-sense` as the comparison baseline.
- **Advanced (default):** `_SENSE_SINGLE_STEP_PROMPT_{EN,PT}` with a
  language-specific `_SENSE_DEFINITIONS_{EN,PT}` block injected via
  `{definitions}`. The definitions block explicitly states the
  dataset's labelling convention: *idiomatic = the conventional fixed
  meaning of the multi-word expression (may be concrete);
  literal = compositional reading or metaphorical extension to another
  referent*. EN examples (*elbow grease*, *flower child*, *silver
  bullet*) anchor EN; PT examples (*roda gigante*, *pronto socorro*,
  *secretária eletrônica*) anchor PT.

The advanced prompt is always invoked in a **single LLM call** that
returns sense + literal exemplars + literal cues + figurative cues in
one JSON object. (Earlier code had a two-step scaffold + decision
variant; it was removed because it scored identically to single-step
at twice the API cost.)

### Language routing

`_prompt_language(language)` returns `"PT"` iff `language.upper() ==
"PT"`. All other inputs (including `"Portuguese-Brazil"`,
`"Portuguese-Portugal"`, `"Turkish"`, etc.) fall through to `"EN"`. So
the dedicated PT prompts are only used for the labelled EN/PT splits —
the 15 zero-shot test languages all see the English advanced prompt,
with input text in the source language and output mirrored in the
source language by the LLM.

## 8. Paraphrase generation (Phase 2)

`src/pipeline/context.py`. Single-step paraphrase prompts in EN and
PT (`_PARAPHRASE_PROMPT_{EN,PT}`).

Logic: if predicted sense is `literal`, keep the sentence; otherwise
ask the LLM to rewrite the sentence with the PIE replaced by its
plain conventional meaning. The rewritten sentence becomes the
figurative-side anchor text for Phase 3.

## 9. Semantic axis (Phase 3)

`src/pipeline/axis.py::build_semantic_axis`. Inputs: compound,
context-text (paraphrase or sentence), and the cue lists from Phase 1.

```
v_lit = normalize(mean(SigLIP_text(  compound
                                   + literal_exemplars
                                   + literal_cues)))
v_fig = normalize(mean(SigLIP_text(  paraphrase
                                   + figurative_cues)))
u     = (v_fig - v_lit) / ‖v_fig - v_lit‖
```

When called from the runner with `return_anchors=True`, the function
also returns the full concatenated anchor matrix (compound + cues +
exemplars + paraphrase). The runner forwards that to Phase 4 when
anchor-based distractor selection is active, so no anchor is encoded
twice.

## 10. Projection + distractor detection (Phase 4)

`src/pipeline/projection.py`.

`compute_projection_state` computes the β-independent per-item state:
fused candidate embeddings, projections `t_i`, residuals `r_i`, and
mean pairwise distances `m_i`. `compute_projections` dispatches the
distractor pick by `config.distractor_mode`:

- **`anchor_max` (default):**
  `d_i = 1 - max_k cos(image_i, anchor_k)`, taken over the full
  anchor pool returned by `build_semantic_axis`. The candidate whose
  best anchor match is the lowest is flagged as the distractor.
- **`axis_residual` (legacy):**
  `d_i = β · r_i + (1-β) · m_i`. With β = 1.0 (current default for the
  legacy mode) this reduces to using only the orthogonal residual.

The oracle modes (`axis_distractor_oracle`, `full_oracle`) override
the predicted `distractor_idx` in the runner with the gold rank-5
candidate's index, providing an upper bound on what distractor
detection could buy.

## 11. Phase 5 — LLM rank-1 refinement

`src/pipeline/ranking.py`. Only invoked when
`use_llm_refinement=True` (the `full` config).

After Phase 4 has removed the predicted distractor, the remaining 4
candidates are sorted by `t_i`. The two with the highest projection
form the *figurative cluster*; the two with the lowest form the
*literal cluster*. The cluster matching the predicted sense is the
*primary cluster*.

The LLM is then asked to choose between the two primary-cluster
candidates given:

- compound + sentence
- the dataset's framing of the predicted sense
- the paraphrase (idiomatic case) or the literal cues (literal case)
- both candidate captions

Two language-agnostic prompt templates exist:
`_RANK1_PROMPT_IDIOMATIC` and `_RANK1_PROMPT_LITERAL`. The LLM
returns `{"choice": "A" or "B"}`; the chosen one becomes rank 1.

The other 3 candidates are placed by projection ordering, distractor
last.

## 12. Final ranking logic

`src/pipeline/ranking.py` exposes:

- `rank_by_projection` — used when `use_llm_refinement=False`. Sorts
  all non-distractor candidates by projection (descending for
  idiomatic, ascending for literal), appends the distractor at rank 5.
- `rank_with_clustering` — used when `use_llm_refinement=True`. The
  cluster + LLM-refinement flow described above.

## 13. Runner orchestration

`src/pipeline/runner.py::PipelineRunner`. Picks the execution path
from `PipelineConfig` and pulls Phase 1+2 outputs from a precomputed
TSV when `precomputed_path` is provided (otherwise calls the LLM
live). The runner now instantiates an `LLMClient` whenever
`use_llm_refinement=True`, regardless of whether Phases 1+2 are
precomputed — fixing an earlier silent-skip bug.

`_warm_split_cache` populates an in-memory map from
(compound, sentence) → cached image / caption / sentence /
compound SigLIP embeddings before iterating items. With a `pool_label`
argument the cache lives under `.embedding_cache/POOL/<label>/...`
instead of clashing with single-split caches.

## 14. LLM caching

`src/models/llm.py` keeps a single persistent SQLite cache at
`.llm_cache.db`. The cache key is `sha256(cache_name, prompt,
provider, model, temperature, response_format)` so different prompts
or different model settings never collide. There is no JSONL log
sidecar — SQLite is the single source of truth.

`ModelConfig` defaults (in `config.yaml`):
- `primary_llm: "openai"`
- `openai_model: "gpt-5.2"`
- `openai_reasoning_effort: "none"`
- `temperature: 0.0`
- (Gemini is configured as fallback only; it has not been used for any
  reported numbers.)

## 15. SigLIP embedding cache

`src/pipeline/embedding_cache.py`. Single root `.embedding_cache/`
with a per-model subdirectory and per-split (or per-pool) leaves:

```
.embedding_cache/google_siglip2_so400m_patch14_384/
├── EN_dev/{sentence,compound,captions,images,meta}.pt
├── EN_xeval/...
├── POOL_tune/...
├── POOL_heldout/...
├── Chinese_test/...
└── paraphrase/<language>_<split>/paraphrase.pt
```

Caches are invalidated by an item-signature hash, so changing the
input set will rebuild automatically.

## 16. Metrics

`src/evaluation/metrics.py`:

- **`nDCG@5`** with relevance vector `[3, 1, 0, 0, 0]` (max ideal DCG
  = 3.631).
- **Top-1 accuracy** — fraction of items whose predicted rank-1
  candidate matches gold rank-1.

`cmd_ablation` additionally reports a **per-config distractor
accuracy** (`DistAcc` — fraction of items whose predicted rank-5
candidate matches gold rank-5), across Total / EN / PT / Idiomatic /
Literal slices. Random baseline for DistAcc is 1 / 5 = 0.20.

## 17. Headline results (tune pool, n = 155)

| Config | nDCG@5 | Top-1 | DistAcc |
|---|---:|---:|---:|
| baseline | 0.7995 | 0.5161 | — |
| baseline_paraphrase | 0.8763 | 0.6323 | — |
| axis_only | 0.8802 | 0.6581 | — |
| axis_distractor (anchor_max) | 0.8871 | 0.6581 | 0.7355 |
| **full** | **0.9166** | **0.7742** | 0.7355 |
| axis_distractor_oracle | 0.9065 | 0.6774 | 1.0000 |
| full_oracle | 0.9327 | 0.7871 | 1.0000 |

Sense classifier (advanced vs basic) on tune pool: **94.2% vs 83.9%**
overall; PT specifically: **89.1% vs 70.9%** (+18.2 pp). Full numbers
in `results.md`.

## 18. Reproducibility / running the system

```bash
# install deps
uv sync

# precompute Phase 1+2 for tune & heldout pools (LLM, no GPU needed)
uv run python main.py precompute --pool tune    --output llm_outputs/tune.tsv
uv run python main.py precompute --pool heldout --output llm_outputs/heldout.tsv

# run the full ablation table on tune (GPU recommended)
uv run python main.py ablation --pool tune --precomputed llm_outputs/tune.tsv

# held-out check (once)
uv run python main.py ablation --pool heldout --precomputed llm_outputs/heldout.tsv

# precompute the 15 zero-shot test languages
uv run python scripts/precompute_test_languages.py

# generate submission TSVs for all ablations
uv run python scripts/submit_all_ablations.py
```

Required environment: `OPENAI_API_KEY`. Reasoning effort is set to
`none` in the config; no special model access required beyond a
standard OpenAI API key with access to `gpt-5.2`.
