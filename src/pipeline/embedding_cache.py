"""Split-level SigLIP embedding cache for baseline experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from src.config import ModelConfig
from src.data.loader import DataItem
from src.models.encoder import SigLIP2Encoder


_CACHE_ROOT = Path(".embedding_cache")
_PARAPHRASE_SUBDIR = "paraphrase"


def _slugify(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def _items_signature(items: list[DataItem]) -> str:
    payload = [
        {
            "compound": item.compound,
            "sentence": item.sentence,
            "candidate_names": [candidate.name for candidate in item.candidates],
        }
        for item in items
    ]
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _texts_signature(texts: list[str]) -> str:
    raw = json.dumps(texts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_dir(
    language: str,
    split: str,
    model_cfg: ModelConfig,
    root: Path = _CACHE_ROOT,
) -> Path:
    model_slug = _slugify(model_cfg.siglip_model)
    return root / model_slug / f"{language}_{split}"


def get_split_cache_dir(
    language: str,
    split: str,
    model_cfg: ModelConfig,
    root: Path = _CACHE_ROOT,
) -> Path:
    """Return the on-disk cache directory for a split."""
    return _cache_dir(language, split, model_cfg, root=root)


def get_paraphrase_cache_dir(
    language: str,
    split: str,
    model_cfg: ModelConfig,
    root: Path = _CACHE_ROOT,
) -> Path:
    """Return the on-disk cache directory for paraphrase-query embeddings.

    Lives under the same root as split embeddings, in a `paraphrase/` subfolder,
    so all SigLIP caches are colocated.
    """
    return _cache_dir(language, split, model_cfg, root=root / _PARAPHRASE_SUBDIR)


def load_or_compute_split_embeddings(
    items: list[DataItem],
    language: str,
    split: str,
    encoder: SigLIP2Encoder,
    model_cfg: ModelConfig,
    root: Path = _CACHE_ROOT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Load cached baseline embeddings for a split, or compute and save them.

    Returns:
        sentence_embs: (N, D)
        caption_embs: (N, 5, D)
        image_embs: (N, 5, D)
        source: "cache" or "computed"
    """
    cache_dir = _cache_dir(language, split, model_cfg, root=root)
    meta_path = cache_dir / "meta.json"
    sentence_path = cache_dir / "sentence.pt"
    compound_path = cache_dir / "compound.pt"
    caption_path = cache_dir / "captions.pt"
    image_path = cache_dir / "images.pt"

    signature = _items_signature(items)
    required_files = [meta_path, sentence_path, compound_path, caption_path, image_path]

    if all(path.exists() for path in required_files):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("language") == language
            and meta.get("split") == split
            and meta.get("model") == model_cfg.siglip_model
            and meta.get("signature") == signature
            and meta.get("n_items") == len(items)
        ):
            sentence_embs = torch.load(sentence_path, map_location="cpu")
            compound_embs = torch.load(compound_path, map_location="cpu")
            caption_embs = torch.load(caption_path, map_location="cpu")
            image_embs = torch.load(image_path, map_location="cpu")
            return sentence_embs, compound_embs, caption_embs, image_embs, "cache"

    cache_dir.mkdir(parents=True, exist_ok=True)

    sentences = [item.sentence for item in items]
    compounds = [item.compound for item in items]
    flat_captions = [candidate.caption for item in items for candidate in item.candidates]
    flat_image_paths = [candidate.image_path for item in items for candidate in item.candidates]

    sentence_embs = encoder.encode_texts(sentences)
    compound_embs = encoder.encode_texts(compounds)
    caption_embs = encoder.encode_texts(flat_captions).view(len(items), 5, -1)
    image_embs = encoder.encode_image_paths(flat_image_paths).view(len(items), 5, -1)

    torch.save(sentence_embs, sentence_path)
    torch.save(compound_embs, compound_path)
    torch.save(caption_embs, caption_path)
    torch.save(image_embs, image_path)

    meta = {
        "language": language,
        "split": split,
        "model": model_cfg.siglip_model,
        "n_items": len(items),
        "embedding_dim": int(sentence_embs.shape[-1]),
        "signature": signature,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return sentence_embs, compound_embs, caption_embs, image_embs, "computed"


def load_or_compute_text_embeddings(
    texts: list[str],
    cache_dir: Path,
    cache_name: str,
    encoder: SigLIP2Encoder,
    model_cfg: ModelConfig,
    extra_meta: dict[str, str] | None = None,
) -> tuple[torch.Tensor, str]:
    """Load or compute cached text embeddings for an arbitrary text list."""
    meta_path = cache_dir / f"{cache_name}_meta.json"
    tensor_path = cache_dir / f"{cache_name}.pt"

    signature = _texts_signature(texts)
    extra_meta = extra_meta or {}

    if meta_path.exists() and tensor_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("model") == model_cfg.siglip_model
            and meta.get("signature") == signature
            and meta.get("n_items") == len(texts)
            and meta.get("extra_meta", {}) == extra_meta
        ):
            return torch.load(tensor_path, map_location="cpu"), "cache"

    cache_dir.mkdir(parents=True, exist_ok=True)
    text_embs = encoder.encode_texts(texts)
    torch.save(text_embs, tensor_path)

    meta = {
        "model": model_cfg.siglip_model,
        "n_items": len(texts),
        "embedding_dim": int(text_embs.shape[-1]),
        "signature": signature,
        "extra_meta": extra_meta,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return text_embs, "computed"
