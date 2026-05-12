"""Parse TSV data files into DataItem objects."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import DataConfig
from src.data.paths import get_paths


def _compound_folder_path(image_dir: Path, compound: str) -> Path:
    """Resolve the on-disk compound folder.

    Folder naming conventions vary across dataset releases \u2014 apostrophes,
    slashes, colons, and other punctuation get rewritten to underscores by
    some filesystems. Lookup tries, in order:
      1. The exact compound name.
      2. The compound with apostrophes (ASCII and curly) normalised to '_'.
      3. A scan of every subdirectory of image_dir, comparing on a
         "lowercased + non-alphanumeric \u2192 _" form. First match wins.

    If nothing matches, returns the exact (non-existent) path so the downstream
    FileNotFoundError points at the original compound name from the TSV.
    """
    exact = image_dir / compound
    if exact.exists():
        return exact

    apos_normalized = compound.replace("'", "_").replace("\u2019", "_")
    fallback = image_dir / apos_normalized
    if fallback.exists():
        return fallback

    if image_dir.exists():
        def _flatten(s: str) -> str:
            # Reduce to alphanumeric-only, lowercased. Different filesystems
            # disagree on how to rewrite apostrophes, spaces, slashes etc. —
            # stripping them all uniformly bridges every common convention.
            return "".join(c for c in s.lower() if c.isalnum())
        target = _flatten(compound)
        for sub in image_dir.iterdir():
            if sub.is_dir() and _flatten(sub.name) == target:
                return sub

    return exact


@dataclass
class CandidateImage:
    name: str
    caption: str
    caption_pt: str | None
    image_path: Path


@dataclass
class DataItem:
    compound: str
    sentence: str
    candidates: list[CandidateImage]
    subset: str | None
    sentence_type: str | None
    expected_order: list[str] | None
    language: str
    split: str


def _parse_expected_order(val: str | None) -> list[str] | None:
    if val is None or (isinstance(val, str) and val.strip() == ""):
        return None
    if isinstance(val, float):
        return None
    try:
        result = ast.literal_eval(val)
        if isinstance(result, list):
            return [str(x) for x in result]
    except (ValueError, SyntaxError):
        pass
    return None


def _load_en_pt_row(
    row: pd.Series, ncols: int, image_dir: Path, language: str, split: str
) -> DataItem:
    compound = row.iloc[0]
    subset = row.iloc[1]
    sentence_type = row.iloc[2]
    sentence = row.iloc[3]
    expected_order = _parse_expected_order(row.iloc[4])
    compound_dir = _compound_folder_path(image_dir, compound)

    is_pt = ncols == 20
    candidates = []
    idx = 5
    for _ in range(5):
        name = row.iloc[idx]
        caption = row.iloc[idx + 1]
        caption_pt = row.iloc[idx + 2] if is_pt else None
        step = 3 if is_pt else 2
        img_path = compound_dir / name
        candidates.append(CandidateImage(name, caption, caption_pt, img_path))
        idx += step

    return DataItem(
        compound=compound,
        sentence=sentence,
        candidates=candidates,
        subset=subset,
        sentence_type=sentence_type,
        expected_order=expected_order,
        language=language,
        split=split,
    )


def _load_test_row(
    row: pd.Series, image_dir: Path, language: str
) -> DataItem:
    compound = row.iloc[0]
    sentence = row.iloc[1]
    expected_order = _parse_expected_order(row.iloc[2])
    compound_dir = _compound_folder_path(image_dir, compound)

    candidates = []
    idx = 3
    for _ in range(5):
        name = row.iloc[idx]
        caption = row.iloc[idx + 1]
        img_path = compound_dir / name
        candidates.append(CandidateImage(name, caption, None, img_path))
        idx += 2

    return DataItem(
        compound=compound,
        sentence=sentence,
        candidates=candidates,
        subset=None,
        sentence_type=None,
        expected_order=expected_order,
        language=language,
        split="test",
    )


def load_data(
    language: str, split: str, data_cfg: DataConfig
) -> list[DataItem]:
    """Load a dataset split. Auto-detects schema from column count."""
    tsv_path, image_dir = get_paths(language, split, data_cfg)

    if not tsv_path.exists():
        raise FileNotFoundError(f"TSV not found: {tsv_path}")

    df = pd.read_csv(tsv_path, sep="\t", header=0, dtype=str)
    df = df.fillna("")
    ncols = len(df.columns)

    items = []
    for _, row in df.iterrows():
        if language in ("EN", "PT"):
            items.append(_load_en_pt_row(row, ncols, image_dir, language, split))
        else:
            items.append(_load_test_row(row, image_dir, language))

    return items


# Pools used by the locked-in tuning protocol (see CLAUDE.md).
# tune    = EN xeval + PT xeval                           (155 items)
# heldout = EN train + EN dev + EN test + PT train+dev+test (155 items)
# Same compounds across both, but disjoint sentences and image batches.
POOLS: dict[str, list[tuple[str, str]]] = {
    "tune": [("EN", "xeval"), ("PT", "xeval")],
    "heldout": [
        ("EN", "train"), ("EN", "dev"), ("EN", "test"),
        ("PT", "train"), ("PT", "dev"), ("PT", "test"),
    ],
}


def load_pool(name: str, data_cfg: DataConfig) -> list[DataItem]:
    """Load a named pool (e.g. 'tune', 'heldout') as one flat item list.

    Items keep their original `language` and `split` attributes; the pool name
    only affects the cache directory used by the runner.
    """
    if name not in POOLS:
        raise ValueError(f"Unknown pool '{name}'. Choices: {sorted(POOLS)}")
    items: list[DataItem] = []
    for lang, split in POOLS[name]:
        items.extend(load_data(lang, split, data_cfg))
    return items
