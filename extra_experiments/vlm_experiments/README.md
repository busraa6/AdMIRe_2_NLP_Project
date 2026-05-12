# Hedgehogs @ AdMIRe 2: Geometric Idiomaticity Ranking

This repository contains the implementation of the **Hedgehogs** pipeline for **Subtask 1 of AdMIRe 2 (MWE-2026)**. Our project focuses on the multilingual task of ranking candidate images based on how effectively they correspond to a potentially idiomatic expression (PIE) in context.

## Methodology: The Semantic Axis Approach
We propose a modular, zero-shot pipeline that decouples sense disambiguation from multimodal alignment. The core innovation is formulating ranking as a geometric projection onto a dynamically constructed **Semantic Axis ($u$)**.

* **Phase 1 & 2: LLM Disambiguation**: An LLM (Gemini 3 Flash) classifies the PIE's sense and generates literal visual cues and paraphrases.
* **Phase 3: Axis Construction**: Literal and figurative centroids are embedded to define the axis: $u = \frac{v_{fig} - v_{lit}}{\|v_{fig} - v_{lit}\|}$.
* **Phase 4: Projection & Distractor Detection**: Candidates are projected ($t_i$) and evaluated for "distractor" status using orthogonal residuals ($r_i$) and average pairwise distance ($m_i$).
* **Phase 5: Axis-Constrained Clustering**: Candidates are grouped into literal and figurative clusters to finalize the ranking.

---

## 📓 Notebook Directory & Results

We conducted four experimental runs to compare the performance of **CLIP (ViT-L/14)** and **SigLIP2 (SO400M)** encoders across English (EN) and Portuguese (PT) development data.

### 1. English Development Set (EN)
* **`en_revisedproposal_run1_clip.ipynb`**: Uses the CLIP encoder. Best **nDCG@5: 0.8654** ($\alpha=0.25, \beta=0.25$).
* **`en_revisedproposal_run1_siglip.ipynb`**: Uses the SigLIP2 encoder. Best **nDCG@5: 0.8126** ($\alpha=0.25, \beta=0.5$).

### 2. Portuguese Development Set (PT)
* **`pt_revisedproposal_run1_clip.ipynb`**: Uses the CLIP encoder. Best **nDCG@5: 0.6496**.
* **`pt_revisedproposal_run1_sglip.ipynb`**: Uses the SigLIP2 encoder. Best **nDCG@5: 0.8723** ($\alpha=0.0, \beta=1.0$).

---

## 📊 Comparative Performance

| Notebook | Lang | Encoder | Best Params | **nDCG@5 Score** |
| :--- | :--- | :--- | :--- | :--- |
| `en_..._clip.ipynb` | EN | CLIP | $\alpha=0.25, \beta=0.25$ | **0.8654** |
| `en_..._siglip.ipynb` | EN | SigLIP2 | $\alpha=0.25, \beta=0.5$ | **0.8126** |
| `pt_..._clip.ipynb` | PT | CLIP | Baseline | **0.6496** |
| `pt_..._sglip.ipynb` | PT | SigLIP2 | $\alpha=0.0, \beta=1.0$ | **0.8723** |

---

## 💡 Key Findings
* **Multilingual Performance**: SigLIP2 demonstrated superior multilingual robustness, improving the Portuguese nDCG@5 score by approximately 34% compared to CLIP.
* **Optimal Representation ($\alpha$)**: Image-only candidate representations ($\alpha=0.0$) consistently outperformed caption-fused models in the Portuguese dataset, likely due to noise in machine-generated captions.
* **Distractor Geometry ($\beta$)**: Achieving our highest score (0.8723) required relying entirely on the orthogonal residual ($\beta=1.0$) to identify distractors.
