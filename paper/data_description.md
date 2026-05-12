# Data Description

## 1. Labelled splits (EN / PT)

The labelled training data covers two languages — English (EN) and
Brazilian Portuguese (PT) — distributed across four splits per language:
`train`, `dev`, `test`, `xeval`.

### Split sizes

| Split | EN | PT | Notes |
|---|---:|---:|---|
| train | 70 | 32 | one sentence per compound |
| dev | 15 | 10 | one sentence per compound |
| test | 15 | 13 | one sentence per compound |
| xeval | 100 | 55 | one sentence per compound; **same compounds as train ∪ dev ∪ test** |

EN totals **200** labelled items across **100 unique compounds**; PT
totals **110** labelled items across **55 unique compounds**.

### Compound overlap structure

This is a critical property of the dataset:

- EN xeval ≡ EN train ∪ EN dev ∪ EN test (in terms of compound
  coverage) — i.e. xeval covers the same 100 EN compounds, but with
  **different sentences and different candidate image batches**.
- The same property holds for PT (xeval covers the same 55 compounds).
- Within `train`/`dev`/`test`, compounds are disjoint.

We exploit this structure in our evaluation protocol (see
`evaluation_protocol.md`).

### TSV schema

Each labelled split is a tab-separated file. Columns:

| Column | Type | Description |
|---|---|---|
| `compound` | string | The PIE; appears once inside `sentence`. |
| `subset` | string | Original Train/Dev/Test marker (informational). |
| `sentence_type` | `idiomatic` / `literal` | The gold sense of `compound` in `sentence`. Present in xeval; absent from dev/test (officially). We use it for evaluation. |
| `sentence` | string | The context sentence. |
| `expected_order` | list of image filenames | Gold ranking from best to worst depiction. Used as the evaluation target. |
| `image{n}_name` | string | Filename of the *n*-th candidate image (n = 1..5). Image files live in the subfolder named after the compound, e.g. `green fingers/10027562830.png`. |
| `image{n}_caption` | string | Machine-generated English caption of the *n*-th image (one of the LLaVA / similar pipeline outputs). |
| `image{n}_caption_pt` | string | *PT only* — independently generated Portuguese caption for the *n*-th image (not a direct translation of the English one). |

So EN labelled rows have 15 columns; PT labelled rows have 20 columns
(the 5 extra are the per-image `caption_pt`).

### Image files

Each compound has its own subfolder under the split's image root,
containing 5 PNGs matching the names listed in `image{n}_name`.

**Folder-name normalisation quirk:** the on-disk folder name sometimes
replaces apostrophes with underscores (e.g. `dog's dinner` → `dog_s
dinner` on disk, `pig's ear` → `pig_s ear`). The loader tries the exact
compound name first and falls back to the underscore-normalised version.

## 2. Zero-shot test data (15 target languages)

For each of the 15 target languages, an unlabelled test set is provided.

### TSV schema (test data)

| Column | Description |
|---|---|
| `compound` | The PIE (in the target language). |
| `sentence` | Context sentence containing the PIE. |
| `expected_order` | **Empty.** Predictions go here. |
| `image{n}_name` | Filename of the *n*-th candidate image (1..5). |
| `image{n}_caption` | English caption of the *n*-th image. |

Test data has 13 columns (no `subset`, no `sentence_type`, no
`caption_pt`).

### Test-set item counts

| Language | Items |
|---|---:|
| Chinese | 180 |
| Georgian | 114 |
| Greek | 209 |
| Igbo | 116 |
| Kazakh | 157 |
| Norwegian | 203 |
| Portuguese-Brazil | 229 |
| Portuguese-Portugal | 221 |
| Russian | 141 |
| Serbian | 364 |
| Slovak | 152 |
| Slovenian | 241 |
| Spanish-Ecuador | 49 |
| Turkish | 181 |
| Uzbek | 121 |
| **Total** | **2 678** |

### Submission format

For CodaBench:
- One TSV per language, named `submission_<ISO-code>.tsv` (e.g.
  `submission_ZH.tsv`, `submission_PT-BR.tsv`).
- Each TSV must include at least the `compound` column (matching key)
  and an `expected_order` column containing the predicted ranking as a
  Python-list-style string: `['img1.png', 'img2.png', ..., 'img5.png']`.
- All 15 TSVs combined into a single zip file with **no
  subdirectories**.

## 3. Disk layout in the repository

```
data/
├── SubtaskA/
│   ├── EN/
│   │   ├── AdMIRe Subtask A Train/train/
│   │   │   ├── subtask_a_train.tsv
│   │   │   └── <compound>/                 # one folder per compound
│   │   │       └── *.png (5 candidates)
│   │   ├── AdMIRe Subtask A Dev (Labelled)/dev/
│   │   ├── AdMIRe Subtask A Test (Labelled)/test/
│   │   └── AdMIRe Subtask A Extended Evaluation (Labelled)/xeval/
│   └── PT/                                  # same structure
└── test/
    ├── Chinese/<compound>/*.png
    ├── Georgian/<compound>/*.png
    ├── ... (15 languages)
    └── admire_file/
        ├── submission_Chinese.tsv          # task TSVs are here
        ├── submission_Georgian.tsv
        └── ...
```

Total uncompressed size: **~4.5 GB** (mostly images). The `data/` tree
is `.gitignore`d.
