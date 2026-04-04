"""SigLIP2 vision-language encoder wrapper."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from src.config import ModelConfig


class SigLIP2Encoder:
    """Encodes texts and images into L2-normalized embeddings using SigLIP2."""

    def __init__(self, config: ModelConfig | None = None):
        self.config = config or ModelConfig()
        self._model = None
        self._processor = None
        model_slug = "".join(
            ch if ch.isalnum() else "_" for ch in self.config.siglip_model
        ).strip("_")
        self._cache_root = Path(".embedding_cache") / "entries" / model_slug
        self._text_cache_dir = self._cache_root / "text"
        self._image_cache_dir = self._cache_root / "image"

    def _load(self):
        if self._model is not None:
            return
        dtype_map = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
        dtype = dtype_map.get(self.config.dtype, torch.float16)
        self._model = AutoModel.from_pretrained(
            self.config.siglip_model,
            torch_dtype=dtype,
            device_map=self.config.device,
        )
        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(self.config.siglip_model)

    def _cache_path(self, cache_dir: Path, key: str) -> Path:
        return cache_dir / f"{key}.pt"

    def _text_cache_key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _image_cache_key(self, path: Path) -> str:
        stat = path.stat()
        payload = f"{path.resolve()}::{stat.st_size}::{stat.st_mtime_ns}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _ensure_cache_dirs(self) -> None:
        self._text_cache_dir.mkdir(parents=True, exist_ok=True)
        self._image_cache_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def _encode_text_batch(self, texts: list[str]) -> torch.Tensor:
        self._load()
        all_embeds = []
        bs = self.config.batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            inputs = self._processor(
                text=batch, padding="max_length", return_tensors="pt", truncation=True
            )
            inputs = {
                k: v.to(self._model.device)
                for k, v in inputs.items()
                if k in ("input_ids", "attention_mask")
            }
            output = self._model.get_text_features(**inputs)
            embeds = output if isinstance(output, torch.Tensor) else output.pooler_output
            embeds = torch.nn.functional.normalize(embeds, dim=-1)
            all_embeds.append(embeds.cpu())
        return torch.cat(all_embeds, dim=0)

    @torch.no_grad()
    def _encode_image_batch(self, images: list[Image.Image]) -> torch.Tensor:
        self._load()
        all_embeds = []
        bs = self.config.batch_size
        for i in range(0, len(images), bs):
            batch = images[i : i + bs]
            inputs = self._processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self._model.device) for k, v in inputs.items() if k == "pixel_values"}
            output = self._model.get_image_features(**inputs)
            embeds = output if isinstance(output, torch.Tensor) else output.pooler_output
            embeds = torch.nn.functional.normalize(embeds, dim=-1)
            all_embeds.append(embeds.cpu())
        return torch.cat(all_embeds, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Encode texts into L2-normalized embeddings."""
        if not texts:
            return torch.empty((0, 0))

        self._ensure_cache_dirs()
        outputs: list[torch.Tensor | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, text in enumerate(texts):
            cache_path = self._cache_path(self._text_cache_dir, self._text_cache_key(text))
            if cache_path.exists():
                outputs[i] = torch.load(cache_path, map_location="cpu")
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            uncached_embs = self._encode_text_batch(uncached_texts)
            for idx, emb in zip(uncached_indices, uncached_embs):
                emb = emb.cpu()
                outputs[idx] = emb
                cache_path = self._cache_path(
                    self._text_cache_dir, self._text_cache_key(texts[idx])
                )
                torch.save(emb, cache_path)

        return torch.stack([emb for emb in outputs if emb is not None], dim=0)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Encode PIL images into L2-normalized embeddings."""
        if not images:
            return torch.empty((0, 0))
        return self._encode_image_batch(images)

    def encode_image_paths(self, paths: list[Path]) -> torch.Tensor:
        """Load images from paths and encode them."""
        if not paths:
            return torch.empty((0, 0))

        self._ensure_cache_dirs()
        outputs: list[torch.Tensor | None] = [None] * len(paths)
        uncached_indices: list[int] = []
        uncached_paths: list[Path] = []

        for i, path in enumerate(paths):
            cache_path = self._cache_path(
                self._image_cache_dir, self._image_cache_key(path)
            )
            if cache_path.exists():
                outputs[i] = torch.load(cache_path, map_location="cpu")
            else:
                uncached_indices.append(i)
                uncached_paths.append(path)

        if uncached_paths:
            images = [Image.open(path).convert("RGB") for path in uncached_paths]
            uncached_embs = self._encode_image_batch(images)
            for idx, emb in zip(uncached_indices, uncached_embs):
                emb = emb.cpu()
                outputs[idx] = emb
                cache_path = self._cache_path(
                    self._image_cache_dir, self._image_cache_key(paths[idx])
                )
                torch.save(emb, cache_path)

        return torch.stack([emb for emb in outputs if emb is not None], dim=0)
