# Distractor Detection — Ideas for non-LLM Phase 4

**Status:** brainstorm; β sweep first, then implement and A/B against current `axis_distractor`.

## Why we need a new approach

Current Phase 4 formula:
```
d_i = β · r_i + (1−β) · m_i
```
where
- `r_i` = orthogonal residual = ‖(x_i − v_lit) − t_i·u‖ (how far candidate i is from the lit↔fig axis)
- `m_i` = mean pairwise distance to the other 4 candidates (visual outlier-ness within the set)

**Observed performance on tune pool (β = 0.5):**

| Config | DistAcc | nDCG@5 |
|---|---:|---:|
| `baseline` (cosine sim to sentence — accidental ordering) | 0.561 | 0.7995 |
| `axis_distractor` (current Phase 4) | 0.503 | 0.8562 |
| `axis_distractor_oracle` (gold rank-5 forced) | 1.000 | **0.9065** |

**Key observations:**
- The current Phase 4 mix is **worse than just "least similar to the sentence"** at picking the distractor.
- Oracle Phase 4 unlocks **+5 nDCG** over the predicted version → the upside from better detection is real and large.
- `m_i` (within-set pairwise distance) is weak because Midjourney-generated candidates share style → the distractor doesn't stand out *visually* enough; it stands out *semantically* relative to anchors we have access to.

## Ideas, ranked by expected payoff

### 1. Anchor-based dissimilarity *(top pick)*

Replace `m_i` with: dissimilarity to **all available text anchors** (compound, paraphrase, literal cues, figurative cues, literal exemplars). The distractor is the candidate whose best-match against any anchor is the lowest.

```python
anchors = [compound, paraphrase] + literal_cues + figurative_cues + literal_exemplars
A = encoder.encode_texts(anchors)                # (K, D), K ≈ 10-15
sims = candidates @ A.T                          # (5, K) cosine
best_anchor_sim = sims.max(axis=1)               # (5,)
d_anchor_i = 1 - best_anchor_sim_i               # higher = more distractor-like
```

**Intuition:** a relevant candidate matches *something* in our anchor pool (a cue, an exemplar, the paraphrase). A distractor matches *nothing*.

**Combined with current residual:**
```
d_i = β · r_i + (1-β) · d_anchor_i
```

### 2. Sense-conditional anchor matching

Use only the anchor pool that corresponds to the predicted sense. Stronger signal when sense is correct, but more brittle when sense is wrong.

```python
if sense == "idiomatic":
    primary_anchors = [paraphrase] + figurative_cues
else:
    primary_anchors = [compound] + literal_cues + literal_exemplars
d_i = 1 - max sim(candidate_i, primary_anchors)
```

Pairs naturally with the 94% sense classifier we already have.

### 3. Replace `m_i` with sentence-similarity gap *(cheapest fix)*

The baseline cosine ordering already beats Phase 4 at distractor detection (0.561 vs 0.503). Just use sentence/paraphrase similarity as the second term:

```
query_emb = paraphrase_emb if sense == "idiomatic" else sentence_emb
d_i = β · r_i + (1-β) · (1 - sim(candidate_i, query_emb))
```

Minimal code change. Reuses cached embeddings. Probably worth trying first because it's free.

### 4. Robust z-score across multiple criteria

Compute several per-candidate outlier scores; aggregate as z-score sum or rank-sum:
- `z(sim to paraphrase)`
- `z(sim to compound)`
- `z(axis residual)`
- `z(mean pairwise distance)` (keep current term as one of many, not the only one)

The candidate that scores most-outlier across multiple axes is the distractor. Robust against any single signal failing.

### 5. Density / Local Outlier Factor (LOF) on anchors

Compute density of each candidate in joint-space relative to its k-nearest anchors. Distractor has lowest density → highest LOF.

More principled but heavier; probably overkill for n=5.

### 6. Reverse-pole margin

For each candidate, compute the *margin* between its similarity to its predicted-sense pole and its anti-sense pole. Distractor has the smallest margin in absolute value (it doesn't lean strongly toward either pole — it's just unrelated).

```
m_i = sim(x_i, fig_anchors_centroid) - sim(x_i, lit_anchors_centroid)
distractor = argmin |m_i|        # ambiguous between poles → unrelated
```

## Recommended sequence

1. **β sweep on current formula** (free; today). If best β still ≪ oracle, current formula is structurally wrong, move on.
2. **Idea #3 (sentence-similarity gap)** — minimal change; reuses cached sentence embeddings.
3. **Idea #1 (anchor-based dissimilarity)** — needs encoding 10-15 short text anchors per item, but those embeddings can be cached too.
4. **Idea #2 (sense-conditional)** layered on top of #1.
5. β sweep again with the new formula.

## Implementation surface

```python
# src/config.py
class PipelineConfig:
    distractor_mode: Literal[
        "axis_residual_pairwise",  # current
        "axis_residual_query",     # idea #3
        "anchor_dissim",           # idea #1
        "anchor_dissim_sense",     # idea #2
    ] = "axis_residual_pairwise"

# src/pipeline/projection.py
def compute_projections(..., distractor_mode="axis_residual_pairwise", anchors=None, query_emb=None):
    ...
    if distractor_mode == "anchor_dissim":
        d = β·r + (1-β)·(1 - max(candidates @ anchors.T, axis=1))
    elif distractor_mode == "axis_residual_query":
        d = β·r + (1-β)·(1 - candidates @ query_emb)
    ...
```

The runner already has `sense`, `paraphrase`, all cues; it just needs to pass them in. No new prompts, no new API calls.

## Evaluation plan

For each candidate distractor mode:
- Run on tune pool, report DistAcc + nDCG.
- Compare against `oracle` upper bound and `axis_distractor` lower bound.
- Pick the mode that closes the most of the (axis_distractor → oracle) gap.

Decision: ship the mode that wins on both EN and PT slices, not just overall.
