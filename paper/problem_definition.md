# MWE-2026 Shared Task: AdMIRe 2

## 1. Problem Statement

Idiomatic expressions are multiword expressions whose meanings are typically
non-compositional — they cannot be derived from the literal definitions of
their constituent words. This produces semantic ambiguity between a literal,
compositional interpretation and a figurative, idiomatic one (e.g.
*devil's advocate*, *green fingers*).

While Large Language Models excel at general language benchmarks, their
ability to robustly handle figurative language remains inconsistent. The
**Advancing Multimodal Idiomaticity Representation 2 (AdMIRe 2)** shared
task at MWE-2026 challenges systems to disambiguate Potentially Idiomatic
Expressions (PIEs) across multiple languages, and asks whether adding a
visual modality alongside text provides informative clues that aid
Vision-Language Models — particularly in light of prior findings that
visual contexts can trigger a *literal bias* in VLMs.

### Task Formulation

Given a context sentence containing a PIE, systems must:
1. Predict the usage type of the sentence (*idiomatic* vs *literal*).
2. Rank a set of five candidate items based on how well each depicts the
   intended meaning of the PIE in that specific context.

The task is divided into two tracks:

- **Images & Text Track:** Rank five candidate **images** using both the
  text context and the visual data.
- **Text-Only Track:** Rank five auto-generated **captions** (each
  describing one of the images) using textual reasoning only.

Our submission targets the **Images & Text Track**.

### Evaluation Metrics

System performance is evaluated using two primary metrics:

- **Top-1 Accuracy** — the correct identification of the single most
  representative image (or caption) for the context.
- **Normalized Discounted Cumulative Gain (nDCG@5)** — measures overall
  ranking quality. The strongly associated sense should be placed first,
  followed by the mildly associated sense. Relevance scores assigned to
  the five gold positions are `[3, 1, 0, 0, 0]`, yielding a maximum ideal
  DCG of 3.631. The metric rewards semantic accuracy without heavily
  penalizing systems for permuting low-relevance / distractor images.

---

## 2. Dataset Overview

The AdMIRe 2 dataset is a cross-lingual benchmark created under the
UniDive COST Action, designed to evaluate zero-shot transfer and
multilingual generalisation in multimodal idiomaticity understanding.

### Language Coverage

The dataset covers **15 typologically diverse target languages**,
varying in language family, script, and NLP resource availability:

> Chinese, Georgian, Greek, Igbo, Kazakh, Norwegian, Portuguese
> (Brazil), Portuguese (Portugal), Russian, Serbian, Slovak, Slovenian,
> Spanish (Ecuador), Turkish, Uzbek.

- **Training Data:** Labelled examples are provided only for **English
  (EN)** and **Brazilian Portuguese (PT-BR)**, inherited from the AdMIRe
  1 iteration. ~70 EN PIEs and ~32 PT PIEs across the labelled splits.
- **Zero-Shot Test Data:** The 15 target languages above are evaluated
  in a strict zero-shot cross-lingual setting. Systems must rely on
  pre-trained knowledge and cross-lingual transfer with **no
  task-specific fine-tuning** in those languages. ~60 PIEs per language.

### Composition and Structure

The dataset specifically targets **nominal compounds** and **verbal
idioms**. A core inclusion criterion is that each expression must
possess both literal and idiomatic interpretations that are plausible
and *imageable*.

Each instance is structured as:

1. **Text context** — at least two manually validated sentences per PIE
   (one literal use, one idiomatic). Sentences are sourced from natural
   corpora, expert construction, or LLM generation.
2. **Visual modality** — five machine-generated images (Midjourney with
   manually written prompts), validated by language experts to cover a
   strict semantic spectrum:
   1. Strongly figurative
   2. Mildly figurative
   3. Mildly literal
   4. Strongly literal
   5. Semantically unrelated distractor
3. **Caption modality** — five automatically generated English captions
   (and Portuguese captions for PT items), one per image, primarily used
   by the text-only track.

### Dataset Limitations (as acknowledged by the organisers)

- **Cultural bias** — the idiomatic examples and visual representations
  were curated by language experts who are academic native speakers,
  which may reflect specific demographic perspectives.
- **Generative-AI artefacts** — visual diversity and depiction quality
  are constrained by biases of the underlying image generation
  (Midjourney) and captioning models.
