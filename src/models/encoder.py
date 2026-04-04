"""SigLIP2 vision-language encoder wrapper."""

from __future__ import annotations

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

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Encode texts into L2-normalized embeddings."""
        if not texts:
            return torch.empty((0, 0))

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
    def encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        """Encode PIL images into L2-normalized embeddings."""
        if not images:
            return torch.empty((0, 0))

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

    def encode_image_paths(self, paths: list[Path]) -> torch.Tensor:
        """Load images from paths and encode them."""
        if not paths:
            return torch.empty((0, 0))
        images = [Image.open(path).convert("RGB") for path in paths]
        return self.encode_images(images)
