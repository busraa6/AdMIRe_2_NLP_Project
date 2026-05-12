# AdMIRe 2: Geometric SigLIP Pipeline & Hyperparameter Tuning

**Team Hedgehogs** | Progress Update & Technical Documentation

This document outlines our progress in developing a zero-shot multimodal ranking pipeline for AdMIRe 2 Subtask A in the notebook with the name "en_pt_pipeline_run1.ipynb" in the same folder with thiis file. This report specifically covers our initial geometric approach, the mathematical formulation of our distractor penalty, and the results of our hyperparameter grid search on the English and Portuguese development sets.

## 1. The Core Approach & Reasoning

Our initial strategy relied on creating a "Semantic Axis" strictly within the visual-semantic embedding space of **SigLIP2**.

Because idioms are difficult to ground visually, we used an LLM (Gemini 2.5 Flash) to disambiguate the sense of the Potentially Idiomatic Expression (PIE) and generate explicit textual cues (literal exemplars, visual cues, and contextual paraphrases). We then projected the candidate images onto an axis built from these text embeddings.

We needed to tune two critical hyperparameters:

1. **Fusion Weight (**$\alpha$**):** Determines how much of the machine-generated caption to blend with the actual image embedding. $x_i = \alpha \cdot x_i^{cap} + (1-\alpha) \cdot x_i^{img}$.

2. **Distractor Penalty (**$\beta$**):** Controls how aggressively we penalize images that fall far off the semantic axis or look visually distinct from the rest of the candidates.

## 2. Pipeline Methodology

The pipeline for this experiment operates as follows:

1. **LLM Cue Generation:** For a given PIE and sentence, the LLM generates a JSON response containing the predicted sense, literal visual cues, figurative visual cues, and a paraphrase. (Note: For Portuguese data, the LLM is prompted to output these cues in English to match the English candidate captions).

2. **Semantic Axis Construction:** We embed the literal cues to form $v_{lit}$ and the figurative paraphrase/cues to form $v_{fig}$. The normalized semantic axis is $u = v_{fig} - v_{lit}$.

3. **Projection & Residuals:** We fuse the candidate images and captions based on $\alpha$. We project these candidates onto the axis ($t_i$) and calculate their orthogonal residual ($r_i$)—how "off-topic" they are.

4. **Distractor Detection:** We calculate the mean pairwise visual distance ($m_i$) for each image compared to the others. We combine this with the residual to find the distractor score:
   $d_i = \beta \cdot r_i + (1 - \beta) \cdot m_i$

5. **Ranking:** The image with the highest $d_i$ is placed at Rank 5. The remaining images are sorted by their projection $t_i$.

## 3. Hyperparameter Grid Search Results

We ran a comprehensive grid search over $\alpha \in [0.0, 0.25, 0.5, 0.75, 1.0]$ and $\beta \in [0.0, 0.25, 0.5, 0.75, 1.0]$. The results evaluated via nDCG@5 (relevance weights: [3, 1, 0, 0, 0]) are summarized below.

| **Language** | **Best α (Fusion)** | **Best β (Distractor)** | **Peak nDCG@5** | **Baseline (No Penalty, β=0)** | 
| **English (EN)** | 0.0 | 0.75 | **0.7459** | 0.6645 | 
| **Portuguese (PT)** | 0.0 | 1.00 | **0.5649** | 0.5557 | 

### Key Insights:

* **Image-Only Embeddings Win (**$\alpha=0.0$**):** Across both languages, performance peaked when $\alpha=0.0$. This proves that fusing machine-generated captions with image embeddings actively harms SigLIP's geometric reasoning. The captions act as vector noise.

* **The Math Works:** Setting $\beta=0.75$ for English yielded a massive \~8% absolute improvement in nDCG@5 over the raw projection ($\beta=0$). The combination of orthogonal residuals and pairwise distance successfully filters out the visual distractor.

* **Cross-Lingual Gap:** The Portuguese scores are notably lower. This suggests that translating PT concepts to English and projecting them into SigLIP space loses cultural/idiomatic nuance.

## 4. Future Work: The Path Forward

The discovery that $\alpha=0.0$ is the optimal setting presents a new opportunity. The machine-generated captions *do* contain valuable semantic information, but SigLIP cannot utilize it geometrically.

**Next Step:** Instead of discarding the captions, we propose feeding them directly to an LLM. By having a powerful LLM (like Gemini 2.5 Pro) read the captions and score them against the intended meaning, we can combine the LLM's deep textual reasoning with SigLIP's Distractor Detection for a "Hybrid" pipeline.

## 5. Technical Instructions: Running the Code on Google Colab

To replicate this grid search pipeline, follow these steps:

### Setup and Authentication

1. Open Google Colab.

2. Click the **Secrets** icon (🔑) on the left sidebar.

3. Add a new secret named `GEMINI_API_KEY` and paste your API key. Enable "Notebook access".

### Data Preparation

1. Compress your dataset folders into a single file named `data.zip`.

2. Upload `data.zip` to the Colab environment via the Files pane.

3. *Note: The script automatically handles extraction and expects the final path structure to be `/content/data/{Language}/{compound}/{image_name}`.*

### Execution

1. Run **Cell 1** to install dependencies (`google-genai`, `transformers`, `scikit-learn`) and initialize the SigLIP model.

2. Run **Cell 2** to extract the `data.zip` file.

3. Run the **LLM Generation Cell**. This will query Gemini for the semantic cues. (The script caches outputs locally to a TSV so you don't burn API credits if you restart the runtime).

4. Run the **Grid Search Cell**. Because SigLIP embeddings are pre-computed and stored in memory in the preceding step, testing all 25 combinations of $\alpha$ and $\beta$ will take only a few seconds.

5. Review the printed console output for the optimal hyperparameter combination.
