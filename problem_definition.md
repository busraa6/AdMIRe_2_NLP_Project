# MWE-2026 Shared Task: AdMIRe 2

## 1. Problem Statement

Idiomatic expressions present a unique challenge in Natural Language Processing (NLP) because their meanings are often not directly inferable from their constituent words. For instance, the expression "devil's advocate" is rarely used with its literal denotation; instead, it describes someone presenting a contentious opinion to provoke debate or test an opposing argument. This creates ambiguity between a literal, compositional interpretation and an idiomatic, non-compositional one. 

The Advancing Multimodal Idiomaticity Representation 2 (AdMIRe 2) shared task challenges the community to assess and improve the ability of models to interpret these idiomatic expressions in multimodal contexts across multiple languages. The addition of a visual modality alongside text is theorized to provide more informative clues to help disambiguate and interpret potentially idiomatic expressions (PIEs).

### The Core Task
Given a context sentence containing a PIE and a set of five candidate items (images or text captions), participating systems are required to:
1. Predict the sentence type (i.e., idiomatic vs. literal) for the given context.
2. Rank the five candidate items based on how well they depict the intended meaning of the PIE in that specific context.

The task features two variations:
* **Images & Text Track:** Systems receive a context sentence containing a PIE and five candidate images to rank.
* **Text-Only Track:** Systems receive a context sentence and five text captions (each describing the content of one of the images) to rank based on how accurately they capture the meaning of the PIE.

---

## 2. Dataset Details

The dataset for AdMIRe 2 expands significantly upon its predecessor to establish a cross-lingual benchmark for multimodal idiomaticity understanding.

### Language Coverage
The dataset evaluates systems across a diverse set of languages, varying in language families, scripts, and NLP resource availability.
* **Training Data:** Publicly available training data is provided only for English (EN) and Brazilian Portuguese (PT-BR).
* **Zero-Shot Test Data (Unseen):** Evaluation includes newly-created test sets for 15 target languages. These include:
  * Chinese
  * Georgian
  * Greek
  * Igbo
  * Kazakh
  * Norwegian
  * Portuguese (Portugal)
  * Portuguese (Brazil)
  * Russian
  * Serbian
  * Slovak
  * Slovenian
  * Spanish (Ecuador)
  * Turkish
  * Uzbek

### Composition and Structure
The dataset focuses on nominal compounds and verbal idioms that possess plausible and imageable interpretations in both their literal and idiomatic senses.

For each language, the dataset contains approximately 60 Potentially Idiomatic Expressions (PIEs). For every PIE across all 15 languages, the models have access to the following components:
* **Text Context:** 2 manually validated context sentences. One sentence uses the expression in its literal meaning, and the other uses it in its idiomatic meaning. The sentences originate from diverse sources, including natural corpus data, expert construction, or large language models.
* **Visual Modality:** 5 automatically generated images (created using manually-written prompts) that were validated by language experts. These images span a spectrum of interpretations:
  1. Strongly figurative
  2. Mildly figurative
  3. Mildly literal
  4. Strongly literal
  5. Semantically unrelated distractor
* **Caption Modality:** 5 automatically generated captions corresponding to each of the generated images, primarily used for the text-only track.

### Data Creation Process
The dataset construction followed a systematic, multi-step process for each target language:

1. **PIE Selection and Translation:** Annotators first selected a subset of English Potentially Idiomatic Expressions (PIEs) from the original AdMIRe 1 dataset and provided their counterparts in each of the new target languages.
2. **Context Sentence Generation:** For the textual modality, at least two context sentences were provided for each PIE (one illustrating the literal meaning, the other the idiomatic meaning). These sentences were gathered from diverse sources, including naturally occurring corpus data, expert construction, and generation via large language models (LLMs).
3. **Image Generation and Validation:** To create the visual modality, 5 distinct images were machine-generated for each PIE using manually-written prompts. These images were carefully designed to cover a specific semantic spectrum (strongly figurative, mildly figurative, mildly literal, strongly literal, and a distractor). Crucially, all generated images were subsequently validated by language experts to ensure accuracy and cultural relevance.
4. **Caption Generation:** Finally, auto-generated captions were produced for each of the validated images. These captions serve as the primary input for the text-only track of the shared task.


# MWE-2026 Shared Task: AdMIRe 2

## 1. Problem Statement

Idiomatic expressions constitute a class of multiword expressions (MWEs) that present a significant challenge in Natural Language Processing (NLP). Their meanings are typically non-compositional, meaning they cannot be directly inferred from the literal definitions of their constituent words. This creates semantic ambiguity between a literal, compositional interpretation and a figurative, idiomatic one (e.g., "devil's advocate" or "green fingers").

While Large Language Models (LLMs) excel on general benchmarks, their ability to robustly understand figurative language remains inconsistent. The Advancing Multimodal Idiomaticity Representation 2 (AdMIRe 2) shared task challenges the research community to improve models' capabilities in disambiguating these expressions across multiple languages. Furthermore, the task investigates whether incorporating a visual modality (alongside text) provides informative clues that aid Vision-Language Models (VLMs) in this disambiguation, especially given that some prior benchmark studies indicate visual contexts can sometimes trigger a "literal bias," making idiomaticity processing more difficult.

### Task Formulation
Given a context sentence containing a Potentially Idiomatic Expression (PIE), systems must:
1. Predict the usage type of the sentence (idiomatic vs. literal).
2. Rank a set of five candidate items based on how accurately they depict the intended meaning in that specific context.

The task is divided into two tracks:
* **Images & Text Track:** Ranking five candidate images using both the text context and visual data.
* **Text-Only Track:** Ranking five auto-generated text captions (which describe the images) using only textual reasoning, without accessing pixel data.

### Evaluation Metrics
System performance is evaluated using two primary metrics:
* **Top-1 Image Accuracy:** The correct identification of the single most representative image or caption.
* **Normalized Discounted Cumulative Gain (nDCG):** Measures the overall ranking quality. The ideal ranking places the strongly associated sense first, followed by the mildly associated sense. The relevance scores assigned to the five positions are `[3, 1, 0, 0, 0]`, yielding a maximum ideal DCG of 3.631. This metric effectively rewards semantic accuracy without heavily penalizing models for permuting the order of the low-relevance or distractor images.

---

## 2. Dataset Details

The AdMIRe 2 dataset is an extensive cross-lingual benchmark created under the UniDive COST Action, designed to evaluate zero-shot transfer and multilingual generalization in multimodal idiomaticity understanding.

### Language Coverage & Setting
The dataset encompasses 15 diverse target languages that vary significantly in language families, scripts, and available NLP resources: Chinese, Georgian, Greek, Igbo, Kazakh, Norwegian, Portuguese (European and Brazilian), Russian, Serbian, Slovak, Slovenian, Spanish (Ecuador), Turkish, and Uzbek. 
* **Training Data:** Labelled training examples are only provided for English (EN) and Brazilian Portuguese (PT-BR), inherited from the previous AdMIRe 1 iteration.
* **Zero-Shot Test Data:** The 15 target languages are evaluated in a strict zero-shot cross-lingual setting, forcing systems to rely on pre-trained knowledge or cross-lingual transfer without task-specific fine-tuning for these languages.

### Composition and Structure
The dataset specifically targets **nominal compounds** and **verbal idioms**. A core requirement for inclusion is that these expressions must possess both literal and idiomatic interpretations that are plausible and "imageable".

For each of the 15 languages, the dataset includes approximately 60 PIEs. The instance structure for each PIE is built through the following process:
1. **Text Context:** At least 2 manually validated sentences per PIE (one illustrating the literal use, one the idiomatic use). These are sourced from natural corpora, expert construction, or LLM generation.
2. **Visual Modality:** 5 machine-generated images (created using Midjourney with manually-written prompts). These images are validated by language experts to ensure they cover a strict semantic spectrum:
   * Strongly figurative
   * Mildly figurative
   * Mildly literal
   * Strongly literal
   * Semantically unrelated distractor
3. **Caption Modality:** 5 automatically generated captions corresponding to each of the generated images, serving as the input for the text-only variation of the task.

### Dataset Limitations
The benchmark acknowledges inherent limitations in its construction process:
* **Cultural Bias:** The idiomatic examples and visual representations were curated by language experts who are academic native speakers, potentially reflecting their specific demographic backgrounds and limiting diverse cultural variations.
* **Generative AI Artifacts:** The visual diversity and depiction quality are heavily constrained by the biases and limitations of the underlying image generation (Midjourney) and captioning models used during the data creation phase.