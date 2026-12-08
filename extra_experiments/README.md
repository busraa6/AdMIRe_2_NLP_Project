# Exploratory Experiments

This folder contains exploratory pipelines that were developed in parallel with the main system in `src/`.
They were run as Google Colab notebooks with Gemini models (the main system uses OpenAI `gpt-5.2`) and were used
to decide on the encoder, the candidate representation and the prompting strategy. Their findings are reported
in the final report ([`nlp_final_report.pdf`](../nlp_final_report.pdf)): the encoder comparison in Appendix D
and the extended multimodal ablation in Appendix F.

Author of the experiments in this folder: Büşra Şahin.

> The numbers below were measured on the AdMIRe 1 English and Portuguese development/training data with these
> notebooks. They use different data splits and LLMs than the main system, so they are not directly comparable
> with the tune/held-out results in [`paper/results.md`](../paper/results.md).

## Overview

| Folder | Question | Main result |
|---|---|---|
| [`vlm_experiments/`](vlm_experiments/) | Which vision-language encoder gives a better literal-to-figurative axis: CLIP (ViT-L/14) or SigLIP2 (SO400M)? | SigLIP2 is much stronger on Portuguese (nDCG@5 0.8723 vs 0.6496); this motivated the choice of SigLIP2 for the main system |
| [`eng_pt/`](eng_pt/) | Geometric axis pipeline with an α/β grid search, then a hybrid pipeline where an LLM scores the image captions and SigLIP2 removes the distractor | Hybrid pipeline: nDCG@5 0.9139 (EN) and 0.9011 (PT) on the development sets |
| [`final_en_pt_experiments/`](final_en_pt_experiments/) | Full ablation of pure-LLM, pure-SigLIP and hybrid ranking, single-phase vs two-phase prompting, CLIP vs SigLIP2 | Hybrid SigLIP2 with two-phase prompting: nDCG@5 0.9149 (EN) and 0.9307 (PT) |

## Findings

1. **Image-only candidate vectors work best (α = 0).** Fusing the machine-generated caption embedding into the
   image embedding lowered nDCG@5 in almost every configuration. The same result holds in the main system.
2. **SigLIP2 over CLIP.** CLIP was slightly better on English (0.8654 vs 0.8126) but collapsed on Portuguese
   (0.6496 vs 0.8723), so SigLIP2 was kept for the multilingual setting.
3. **The distractor penalty matters.** Combining the orthogonal residual to the axis with the mean pairwise
   distance raised English nDCG@5 from 0.6645 to 0.7459 in the purely geometric pipeline.
4. **Captions are useful to an LLM, not to the encoder.** Letting the LLM score the five captions (Phase 2) and
   using SigLIP2 only for distractor detection gave the largest jump (about 0.74 to above 0.90 nDCG@5).
5. **Two-phase prompting beats single-phase prompting.** Extracting the meaning first and scoring captions in a
   separate call avoids biasing the cues towards the captions.

## Notebooks

| Notebook | Content |
|---|---|
| `vlm_experiments/{en,pt}_revisedproposal_run1_{clip,siglip,sglip}.ipynb` | Encoder comparison with α/β grid search per language |
| `eng_pt/en_pt_pipeline_run1.ipynb` | Geometric SigLIP2 axis pipeline and α/β grid search ([notes](eng_pt/eng_pt_pipeline1_readme.md)) |
| `eng_pt/en_pt_pipeline_run2.ipynb` | Hybrid LLM caption scoring + SigLIP2 distractor detection ([notes](eng_pt/eng_pt_pipeline2_readme.md)) |
| `eng_pt/15lang_submission_generation.ipynb` | First version of the submission generator for the 15 zero-shot test languages |
| `final_en_pt_experiments/final_en_pt_results.ipynb` | Final ablation matrix for English and Portuguese ([notes](final_en_pt_experiments/README.md)) |
| `final_en_pt_experiments/15langs.ipynb` | Submission pipeline for the 15 test languages with the hybrid configuration, and a cost/latency analysis explaining why the two-call Gemini 2.5 Pro pipeline was not run on the full test set (the team submitted with the OpenAI-based pipeline in `src/` instead) |
| `eng_pt/llm_outputs2_{EN,PT}_dev_v2.tsv` | Cached LLM outputs (sense, cues, paraphrases) for the development sets |

## Running

The notebooks expect a Colab runtime with a GPU, the AdMIRe data uploaded as `data.zip`, and a Gemini API key
stored in Colab Secrets as `GEMINI_API_KEY`. The cached TSV files let the geometric parts run without new LLM calls.
