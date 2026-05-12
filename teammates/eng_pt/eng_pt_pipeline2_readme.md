# AdMIRe 2: The Hybrid LLM-SigLIP Pipeline

**Team Hedgehogs** | Progress Update & Technical Documentation
This document outlines our progress in developing a zero-shot multimodal ranking pipeline for AdMIRe 2 Subtask A in the notebook with the name "en_pt_pipeline_run1.ipynb" in the same folder with thiis file.
It explains our transition from a purely geometric baseline to a **Hybrid LLM-Caption + SigLIP-Vision Pipeline** for AdMIRe 2 Subtask A. This approach yielded a massive performance increase, achieving **>0.90 nDCG@5** on both English and Portuguese development sets, and represents our final methodology.

## 1. The Core Problem & Our Reasoning

In our initial baseline grid search, we discovered that fusing image embeddings with machine-generated caption embeddings actively harmed performance ($\alpha=0.0$ was the optimal setting).

**The Insight:** SigLIP is excellent at geometric visual-semantic mapping but struggles to meaningfully combine synthetic machine captions with raw images. The captions acted as "noise" in the vector space. However, **Large Language Models (LLMs) excel at textual reasoning.** The machine-generated captions *do* contain valuable semantic clues; they just needed to be interpreted by an LLM instead of SigLIP.

**The Solution:** We offloaded the caption reasoning to **Gemini 2.5 Pro** and restricted SigLIP to evaluating purely visual geometries, creating a powerful "Hybrid" ranking system.

## 2. The Hybrid Pipeline Architecture

Our new pipeline operates in 5 distinct phases, splitting the workload between textual reasoning and visual anomaly detection:

### Textual Reasoning (LLM)

* **Phase 1: Meaning Extraction.** The LLM reads the Potentially Idiomatic Expression (PIE) and context sentence. It classifies the sense (literal/idiomatic) and generates literal exemplars, visual cues, and a contextual paraphrase.

* **Phase 2: Caption Scoring.** The LLM is fed the intended meaning alongside the **5 machine-generated image captions**. It reasons about the text and assigns a score (0-100) to each caption based on how well it aligns with the intended context.

### Visual Geometry (SigLIP)

* **Phase 3: Semantic Axis.** Using SigLIP text embeddings, we construct a unit axis $u$ from the literal anchor text ($v_{lit}$) to the figurative anchor text ($v_{fig}$).

* **Phase 4: Distractor Detection.** We project the 5 candidate *images* (vision-only, $\alpha=0.0$) onto this axis. We calculate an orthogonal residual ($r_i$) and pairwise distance ($m_i$). We apply our previously optimized distractor penalty formula: $d_i = 0.75 \cdot r_i + 0.25 \cdot m_i$. The image with the highest $d_i$ score is tagged as the "Distractor" and forced to **Rank 5**.

### Hybrid Ranking

* **Phase 5: The Merge.** With the Distractor removed by SigLIP, the remaining 4 images are sorted strictly by the **Phase 2 LLM Caption Score** (highest to lowest).

## 3. Dealing with API Constraints

During development, this two-phase LLM approach hit Google's API rate limits, resulting in `503 Service Unavailable` errors during traffic spikes. We implemented two critical upgrades:

1. **Model Upgrade:** We shifted from `gemini-2.5-flash` to `gemini-2.5-pro` for superior, deep semantic reasoning.

2. **Exponential Backoff:** We wrapped the API calls in a robust retry loop that waits progressively longer (5s, 10s, 20s, etc.) upon encountering a 503 error, ensuring the pipeline never fails on large datasets.

## 4. Evaluation Results

This hybrid approach resulted in an extraordinary leap in performance across the board compared to our baseline (\~0.74 nDCG).

| **Language** | **Overall nDCG@5** | **Overall Top-1** | **Literal nDCG@5** | **Literal Top-1** | **Idiomatic nDCG@5** | **Idiomatic Top-1** | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **English (EN)** | **0.9139** | **0.8667** | 0.9871 | 1.0000 | 0.8302 | 0.7143 | 
| **Portuguese (PT)** | **0.9011** | **0.8000** | 0.8267 | 0.6000 | 0.9755 | 1.0000 | 

### Key Observations:

1. **Near-Perfect Top-1 Retrieval:** For English literal phrases and Portuguese idiomatic phrases, the system identified the exact correct #1 image **100% of the time**.

2. **Cross-Lingual Robustness:** By forcing the LLM to translate Portuguese concepts into English internally (matching the English image captions), we maintained a >0.90 nDCG score in a zero-shot cross-lingual setting.

3. **Synergy:** The LLM perfectly ordered the relevant images, while SigLIP successfully caught and demoted the completely unrelated "noise" images that the LLM couldn't filter based on captions alone.

## 5. Technical Instructions: How to Run on Google Colab

To replicate this hybrid pipeline or generate predictions, follow these steps in Google Colab:

### Step 1: Secure the API Key

1. Click on the **Secrets** icon (🔑) on the left sidebar of Colab.

2. Add a new secret named `GEMINI_API_KEY` and paste your Google Gemini API key.

3. Toggle "Notebook access" to **ON**.

### Step 2: Upload Data

1. Zip your data folders into a single file named `data.zip`.

   * *Note: The code expects the unzipped structure to be `/content/data/{Language}/{compound}/{image_name}`.*

2. Upload `data.zip` to your Colab workspace.

### Step 3: Execute the Notebook

1. Run **Cell 1** to install dependencies (`google-genai`, `transformers`, etc.) and load the SigLIP model into the GPU.

2. Run **Cell 2** to automatically extract `data.zip` to the correct paths.

3. Run the **LLM Generation Cell**. This runs Phase 1 and Phase 2.

   * *Note: Due to the exponential backoff, you may see `API Error (503)... Retrying` logs. This is normal and prevents the script from crashing during rate limits.*

4. Run the **SigLIP Embeddings Cell** to precompute visual vectors.

5. Run the **Hybrid Evaluation Cell** to apply the Phase 4/5 logic and view the final nDCG and Top-1 metrics.
