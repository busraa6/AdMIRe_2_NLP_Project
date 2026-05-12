# Evaluation Protocol

This note documents how we used the AdMIRe 2 labelled splits without
mixing tuning and final testing. The protocol exploits a deliberate
structural property of the dataset (see `data_description.md`):

> For both EN and PT, the `xeval` split shares the **same compound
> inventory** as `train ∪ dev ∪ test`, but with **disjoint sentences**
> and **disjoint candidate image batches**.

## Core rule

Tuning is done **only on `xeval`** (combined EN+PT). Internal held-out
checks are done **only on `train ∪ dev ∪ test`** (combined EN+PT). The
multilingual `data/test/*` is touched **once** at the very end via the
CodaBench platform submission.

## Pool definitions

| Pool | EN items | PT items | Total | Composition | Role |
|---|---:|---:|---:|---|---|
| `tune` | 100 | 55 | **155** | EN xeval + PT xeval | hyperparameter tuning, prompt iteration, all ablations, axis fitting |
| `heldout` | 100 | 55 | **155** | EN train+dev+test ∪ PT train+dev+test | internal held-out generalisation check (touched once) |
| platform test | — | — | 2 678 | `data/test/` 15 zero-shot languages | one-shot submission to CodaBench |

The two pools share the same compound inventory (100 EN + 55 PT) but
zero sentence or image overlap, so passing on `heldout` after tuning on
`tune` is a meaningful "did our choices generalise?" check.

The two pools are defined in `src/data/loader.py::POOLS` and exposed
via the `--pool {tune,heldout}` CLI flag on `run`, `ablation`,
`precompute`, `sweep-beta`, and `evaluate-sense`.

## Recommended workflow

1. **Method development on `--pool tune`.** Prompt iteration, ablation
   tables, β sweeps, distractor-mode comparison — all on the 155 tune
   items.
2. **Freeze the configuration** when tune-pool numbers plateau.
3. **Run once on `--pool heldout`.** Report this as the internal
   held-out result in the paper; if it sits within a couple of nDCG
   points of tune, the choices generalise.
4. **Generate platform submissions** for the 15 zero-shot languages with
   `scripts/submit_all_ablations.py` and the chosen config. Touch the
   platform's labelled gold once (the leaderboard).

## Why this protocol is safer than the obvious alternative

A more obvious split would be: tune on train, validate on dev, hold out
xeval. The problem is that `xeval` is **structurally a superset** of
train+dev+test in compound coverage. Any decisions tuned by touching
`xeval` would leak compounds into the held-out comparison. By tuning
exclusively on `xeval` and holding out the rest, we get:

- Same compound inventory on both pools (fair).
- **Stronger generalisation signal** — the held-out pool has both new
  sentences *and* new image batches relative to tune. A pure same-PIE
  generalisation check.
- Larger tune pool (155) than the conventional train-only setup (102),
  giving more stable α/β estimates and more anchor data for any future
  global-axis fitting.

## Cross-language overlap notes

The 15 zero-shot test languages were created by selecting subsets of
English PIEs and adapting them. There is therefore **conceptual overlap
between SubtaskA and `data/test/`** even when exact strings differ. A
few exact-string overlaps observed locally:

- `Portuguese-Brazil` vs PT labelled data: *disco voador*, *livro
  aberto*, *ovelha negra*.
- `Portuguese-Portugal` vs PT labelled data: *algodão doce*, *disco
  voador*, *mercado negro*, *ovelha negra*.

For the other 13 languages, exact-string overlap is low but the
underlying PIE concepts overlap by design via translation. We treat
`data/test/Portuguese-Brazil` as conceptually close to our PT labelled
data and never use any test-set item in tuning.
