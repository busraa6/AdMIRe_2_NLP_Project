# Global Figurative-vs-Literal Direction (Latent-Walk Axis)

**Status:** plan only — implement if time permits.

## Motivation

Phase 3 currently builds a **per-item** axis `u = normalize(v_fig − v_lit)` from a handful of LLM-generated text anchors. With ~10 anchors per item this is noisy, and the axis lives entirely in SigLIP's text subspace (suffers from the modality gap when projecting images).

Idea: learn a **single global direction** `u_global` in SigLIP space — analogous to latent-space attribute walks in StyleGAN ("smile" / "age" directions). Train it once on labeled EN+PT training data, reuse for every item including the 15 zero-shot languages.

## What labels we have (free)

Each EN/PT training row gives us:

| `expected_order` slot | Relevance | What it is |
|---|---|---|
| 1 | 3 | strong correct-sense image |
| 2 | 1 | weak correct-sense image |
| 3 | 0 | opposite-sense image |
| 4 | 0 | other opposite-sense image |
| 5 | 0 | distractor (skip — off-axis) |

Combined with `sentence_type ∈ {idiomatic, literal}`, slots 1–4 are cleanly labeled fig vs lit. Roughly **70 EN + 32 PT compounds × ~3–5 sentences each ≈ 300–500 items × 4 images = 1200–2000 labeled image embeddings**, plus the text anchors per item.

## Recipe

```python
fig_pts, lit_pts = [], []

for item in train(EN) + train(PT):
    correct_imgs  = encode_images(images[expected_order[:2]])   # rank 1, 2
    opposite_imgs = encode_images(images[expected_order[2:4]])  # rank 3, 4

    if item.sentence_type == "idiomatic":
        fig_pts += correct_imgs;  lit_pts += opposite_imgs
    else:
        lit_pts += correct_imgs;  fig_pts += opposite_imgs

    # Text anchors (reuse precomputed LLM outputs)
    fig_pts += encode_texts([paraphrase, *fig_cues])
    lit_pts += encode_texts([compound, *lit_exemplars, *lit_cues])

# Per-compound centering — kill compound identity, keep only sense signal
fig_pts = center_per_compound(fig_pts)
lit_pts = center_per_compound(lit_pts)
```

Then either:

**Option A — Mean-difference (simple)**
```python
u_global = normalize(fig_pts.mean(0) - lit_pts.mean(0))
```

**Option B — Linear probe (usually better)**
```python
X = np.vstack([fig_pts, lit_pts])
y = [1]*len(fig_pts) + [0]*len(lit_pts)
clf = LogisticRegression(max_iter=1000).fit(X, y)
u_global = normalize(clf.coef_[0])
```

The probe accounts for within-class variance; mean-diff doesn't. Try both, pick by held-out nDCG.

## Per-compound centering — why it matters

Without it, `u_global` is dominated by which compounds happened to appear most in training, not the lit↔fig distinction. Subtracting each compound's centroid before the global mean isolates the sense direction.

## How `u_global` plugs into the pipeline

Add to `PipelineConfig`:
```python
axis_mode: Literal["local", "global", "hybrid", "pca_oriented"] = "local"
axis_blend: float = 0.5   # only used when axis_mode == "hybrid"
```

Modes:
1. **`local`** — current behavior (`v_fig − v_lit` per item).
2. **`global`** — use `u_global` directly. `v_lit` per item still used as projection origin.
3. **`hybrid`** — `u = normalize(λ·u_global + (1−λ)·u_local)`. Stability of global + per-item nuance.
4. **`pca_oriented`** — fit PCA on the per-item 22-point cloud (compound + cues + exemplars + paraphrase + 5 fused candidates), take PC1, then orient by `sign(PC1 · u_global)`.

## Why this should help

- **More data → less noise** in the axis estimate.
- **Mixed modalities on the same axis** directly attacks the modality gap: the direction is trained to be consistent across text and image SigLIP embeddings.
- **Language-agnostic** — image embeddings carry no language; text anchors are mostly English. Reusable for all 15 zero-shot test languages.
- **Cacheable** — fit once, save to `.npy`, load at inference. Adds zero latency to test-time pipeline.

## Concrete deliverables (when implementing)

1. `src/pipeline/global_axis.py`
   - `fit_global_axis(items, encoder, llm_outputs_path) → np.ndarray (1024,)`
   - Internally: build `fig_pts`, `lit_pts`, per-compound centering, fit Option A or B.
   - Save/load helpers (`save_axis(path)`, `load_axis(path)`).

2. CLI command in `main.py`:
   ```
   python main.py fit-axis --languages EN,PT --split train \
                          --precomputed llm_outputs/EN_train.tsv,llm_outputs/PT_train.tsv \
                          --method probe \
                          --output cache/u_global.npy
   ```

3. Wire `axis_mode` into `PipelineRunner`:
   - `local` (default) keeps current `axis.py` behavior.
   - `global` / `hybrid` / `pca_oriented` use `u_global` loaded from `cache/u_global.npy`.

4. Ablation entry in `ABLATION_CONFIGS` for each mode.

## Evaluation plan

Run on EN/dev and PT/dev:

| Run | axis_mode | Expected effect |
|---|---|---|
| baseline | (Phase 0, no axis) | 0.7641 EN |
| current | `local` | reference Phase 1–5 number |
| global | `global` | should match or beat `local` if global signal is real |
| hybrid (λ=0.5) | `hybrid` | best of both, often top performer |
| pca_oriented | `pca_oriented` | tests whether per-item PCA + global sign helps |

Decision: ship the mode that wins on EN/dev *and* PT/dev (no overfitting to one language).

## Risk / things that could go wrong

- **Compound leakage**: if a test compound also appears in training, `u_global` may overfit to it. Per-compound centering mitigates this; a stricter test would hold out compounds.
- **Dataset imbalance**: if EN train has many more idiomatic than literal sentences (or vice versa), Option A's mean-diff is biased — use Option B with `class_weight="balanced"`.
- **Modality imbalance**: if text anchors vastly outnumber image points per item, `u_global` will be text-dominated. Consider per-modality weighting (e.g. each item contributes equal text + image mass).
- **Zero-shot languages**: anchors come out of the LLM in the test-set language. SigLIP's text encoder is strongest in English, so the cross-lingual gap may show up in the text-anchor branch. Image-only `u_global` (drop the text anchors) is a fallback worth testing.

## Connection to JL

Not needed at this scale (~2k points × 1024 dims fits trivially). Mentioning so we don't reach for it reflexively. JL would only matter if we expanded to a much larger pretraining-style corpus.
