"""Map (language, split) to TSV path and image directory."""

from pathlib import Path

from src.config import DataConfig


# EN xeval TSV has a different name
_EN_TSV_NAMES = {
    "train": "subtask_a_train.tsv",
    "dev": "subtask_a_dev.tsv",
    "test": "subtask_a_test.tsv",
    "xeval": "subtask_a_xe.tsv",
}

_PT_TSV_NAMES = {
    "train": "subtask_a_train.tsv",
    "dev": "subtask_a_dev.tsv",
    "test": "subtask_a_test.tsv",
    "xeval": "subtask_a_xp.tsv",
}


def get_paths(
    language: str, split: str, data_cfg: DataConfig
) -> tuple[Path, Path]:
    """Return (tsv_path, image_dir) for a given language and split.

    For EN/PT training data, image_dir is the split subfolder containing
    compound subfolders. For test languages, images are in data/test/{Language}/.
    """
    if language == "EN":
        base = data_cfg.en_dir(split)
        tsv = base / _EN_TSV_NAMES[split]
        image_dir = base
    elif language == "PT":
        base = data_cfg.pt_dir(split)
        tsv = base / _PT_TSV_NAMES[split]
        image_dir = base
    else:
        # Zero-shot test languages
        tsv = data_cfg.data_root / "test" / "admire_file" / f"submission_{language}.tsv"
        image_dir = data_cfg.data_root / "test" / language
    return tsv, image_dir
