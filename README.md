# AdMIRe 2 — Multimodal Idiomaticity Ranking

**Team Hedgehogs** · YZV405E 2025-26 · MWE-2026 Shared Task

A zero-shot pipeline for AdMIRe 2 Subtask A (Images & Text). Given a
context sentence containing a Potentially Idiomatic Expression (PIE)
and 5 candidate images, the system ranks the images from best to worst
depiction of the PIE's meaning in that sentence.

**Headline result on the tune pool (n = 155):** `full` config reaches
**0.9166 nDCG@5 / 0.7742 Top-1** with the dataset-aligned sense
prompt + anchor-based distractor + Phase 5 LLM refinement. On the
held-out pool it generalises to **0.9221 nDCG@5 / 0.8129 Top-1**.
Detailed numbers are in [`paper/results.md`](paper/results.md).

**Team:** Sude Dilay Tunç, Büşra Şahin, Mehmet Emin Acar (Istanbul Technical University)

**Final report:** [`nlp_final_report.pdf`](nlp_final_report.pdf) (system description, ablations and the
official CodaBench results). Project proposal: [`proposal.pdf`](proposal.pdf).

---

## Reproducing the paper

The pipeline has six phases (Phase 0 + Phases 1-5). Phases 1-2 (sense
+ paraphrase) are pre-computed once with the LLM and cached as TSVs.
Phases 3-5 are deterministic given those TSVs and the SigLIP encoder.

We commit the precomputed Phase 1+2 outputs in
[`llm_outputs/`](llm_outputs/), so you can reproduce all reported
numbers **without paying for any LLM calls** unless you run the `full`
ablation (which calls the LLM once per item in Phase 5).

### 0. Prerequisites

- Python 3.12
- A GPU (we used Colab A100; T4 16 GB works)
- `uv` for dependency management
  ([install](https://docs.astral.sh/uv/getting-started/installation/))
- Data (4.5 GB) — see "Getting the data" below

### 1. Clone and install

```bash
git clone <repo-url> YZV405E_2526_Hedgehogs
cd YZV405E_2526_Hedgehogs
uv sync
```

### 2. Getting the data

The full dataset is 4.5 GB of images and is **not** in this repo. It
must be obtained from the shared-task organizers:

- AdMIRe 2 official data → place under `data/SubtaskA/EN`,
  `data/SubtaskA/PT`, and `data/test/<language>/` per the official
  layout.

Expected layout (see [`paper/data_description.md`](paper/data_description.md)
for the full schema):

```
data/
├── SubtaskA/
│   ├── EN/AdMIRe Subtask A {Train,Dev,Test,Extended Evaluation}/...
│   └── PT/AdMIRe Subtask A PT {Train,Dev,Test,Extended Evaluation}/...
└── test/<15 zero-shot languages>/
```

### 3. Set the LLM key

```bash
export OPENAI_API_KEY=sk-...
```

Default model is `gpt-5.2`, reasoning effort `none`. Configure in
[`config.yaml`](config.yaml).

### 4. Reproduce the tune-pool ablation table

```bash
uv run python main.py ablation --pool tune --precomputed llm_outputs/tune.tsv
```

This loads the **155-item tune pool** (EN xeval + PT xeval), reads the
precomputed Phase 1+2 outputs, encodes images with SigLIP2 (first run
encodes, later runs hit the disk cache), and prints the full ablation
table across Total / EN / PT / Idiomatic / Literal slices.

The `full` config makes a Phase 5 LLM call per item (~155 calls,
single-step prompt, ~$0.30); the other 8 ablation configs do not.

### 5. Reproduce the held-out check

```bash
uv run python main.py ablation --pool heldout --precomputed llm_outputs/heldout.tsv
```

Same machinery, on the 155-item held-out pool (EN+PT train+dev+test).

### 6. Regenerate the sense-classifier report

```bash
uv run python main.py evaluate-sense --pool tune --output outputs/sense_eval_tune.json
```

Compares the *basic* control prompt against the *advanced* prompt
across all 155 tune items, with per-slice precision/recall/F1, full
confusion matrices, and a complete table of every item each prompt
got wrong. Writes JSON + Markdown.

### 7. Generate the submission for the 15 zero-shot test languages

Two-step process, both resumable:

```bash
# Phase 1+2 for each test language (~5400 LLM calls, ~$5-10 if not cached)
uv run python scripts/precompute_test_languages.py

# All 7 ablations × 15 languages = 105 submission TSVs
uv run python scripts/submit_all_ablations.py
```

Both scripts auto-discover the 15 languages from `data/test/`. The
SQLite LLM cache means re-runs after a failure are nearly free.

The pre-built CodaBench-ready zips (with files renamed to 2-letter
language codes, no subfolders) are in
[`submission_zips/`](submission_zips/). The recommended submission
is `submission_zips/submissions_full_codabench.zip`.

---

## Evaluation protocol (locked in)

We use two pools defined in [`src/data/loader.py::POOLS`](src/data/loader.py):

| Pool | Composition | Role |
|---|---|---|
| `tune` | EN xeval + PT xeval (155 items) | hyperparameter tuning, prompt iteration, all ablations |
| `heldout` | EN+PT train+dev+test (155 items) | internal held-out check, touched once |

The pools share the same 100 EN + 55 PT compounds but have **disjoint
sentences and disjoint candidate image batches**, so heldout is a
real "same-PIE, new-data" generalisation check.

`data/test/` (15 zero-shot languages, ~2 700 items) is the final
platform submission target — touched once, via CodaBench.

Full rationale in [`paper/evaluation_protocol.md`](paper/evaluation_protocol.md).

---

## Where to find things

| You want… | Look at… |
|---|---|
| Headline numbers, ablation tables, mismatch examples | [`paper/results.md`](paper/results.md) |
| Every LLM prompt template the system uses | [`paper/prompts.md`](paper/prompts.md) |
| Problem statement and dataset description | [`paper/problem_definition.md`](paper/problem_definition.md), [`paper/data_description.md`](paper/data_description.md) |
| End-to-end technical reference for the codebase | [`paper/technical.md`](paper/technical.md) |
| Locked-in evaluation protocol | [`paper/evaluation_protocol.md`](paper/evaluation_protocol.md) |
| Design notes for distractor detection ideas | [`distractor_detection_ideas.md`](distractor_detection_ideas.md) |
| Future-work plan: global figurative axis | [`global_axis_plan.md`](global_axis_plan.md) |
| Pre-built CodaBench submission zips | [`submission_zips/`](submission_zips/) |
| Final report and proposal | [`nlp_final_report.pdf`](nlp_final_report.pdf), [`proposal.pdf`](proposal.pdf) |
| Exploratory Gemini pipelines and the CLIP vs SigLIP2 study (report appendices D and F) | [`extra_experiments/`](extra_experiments/) |

---

## Repository layout

```
YZV405E_2526_Hedgehogs/
├── main.py                       # CLI entry point
├── config.yaml                   # model + pipeline defaults
├── src/                          # the actual pipeline
│   ├── config.py                 # Config dataclasses + ABLATION_CONFIGS
│   ├── data/{loader,paths,submission}.py
│   ├── models/{encoder,llm}.py
│   ├── pipeline/                 # phases 0-5 + runner + caches
│   └── evaluation/metrics.py
├── scripts/                      # standalone helper scripts
│   ├── precompute_test_languages.py
│   ├── submit_all_ablations.py
│   └── diagnose_pt_sense.py
├── paper/                        # writeup-ready docs (see table above)
├── llm_outputs/                  # committed Phase 1+2 cache
│   ├── tune.tsv
│   └── heldout.tsv
├── outputs/                      # sense_eval reports
├── submission_zips/              # pre-built CodaBench zips
├── data/                         # 4.5 GB, NOT in git — see "Getting the data"
├── extra_experiments/            # exploratory notebooks: encoder study, hybrid Gemini pipelines (see its README)
├── nlp_final_report.pdf          # final report
└── proposal.pdf                  # original project proposal
```

---

## Available CLI commands

```bash
uv run python main.py <command> --help
```

| Command | Purpose |
|---|---|
| `baseline` | Run Phase 0 only on a single split. |
| `run` | Run a chosen ablation on a split or pool, optionally write predictions to TSV. |
| `ablation` | Run all configs on a split or pool; print per-slice comparison + sense classifier accuracy. |
| `sweep-beta` | Fast β sweep for the residual-based distractor. |
| `precompute` | Run Phases 1+2, dump prompts/responses to a human-readable TSV. |
| `evaluate-sense` | Compare basic vs advanced sense prompts; full mismatch tables in JSON + Markdown. |
| `submit` | Generate per-language submission TSVs from `data/test/`. |
| `evaluate` | Compute metrics from an existing prediction TSV. |
| `cache-embeddings`, `cache-paraphrase-embeddings` | Pre-warm SigLIP caches. |

Most commands accept `--pool {tune,heldout}` to operate on the
locked-in pools.

---

## Pipeline at a glance

```
Phase 0  Baseline: cosine(sentence_emb, fused_candidate_emb), α=0 wins
Phase 1  Sense classification (LLM) — dataset-aligned advanced prompt, 94% acc on tune
Phase 2  Paraphrase (LLM)            — rewrite sentence with conventional meaning if idiomatic
Phase 3  Semantic axis               — v_lit, v_fig, u = (v_fig − v_lit)/‖·‖
Phase 4  Projection + distractor     — anchor_max: d_i = 1 − max cos(image_i, anchor_k)
                                        Demote argmax(d_i) to rank 5.
Phase 5  LLM rank-1 refinement       — pick between top 2 in the sense-matching cluster
```

Full math, prompt templates, and ablation tables in `paper/`.
