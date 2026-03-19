"""Phase 0: Cosine similarity baseline ranking."""

from __future__ import annotations

import torch

from src.config import PipelineConfig
from src.data.loader import DataItem
from src.models.encoder import SigLIP2Encoder


def rank_baseline(
    item: DataItem,
    encoder: SigLIP2Encoder,
    config: PipelineConfig,
) -> list[str]:
    """Rank candidates by cosine similarity of fused embeddings to sentence embedding.

    Fusion: x_i = alpha * caption_emb + (1-alpha) * image_emb
    """
    # Encode sentence
    sentence_emb = encoder.encode_texts([item.sentence])[0]

    # Encode captions
    captions = [c.caption for c in item.candidates]
    caption_embs = encoder.encode_texts(captions)

    # Encode images
    image_paths = [c.image_path for c in item.candidates]
    image_embs = encoder.encode_image_paths(image_paths)

    # Fuse
    alpha = config.alpha
    fused = alpha * caption_embs + (1 - alpha) * image_embs
    fused = torch.nn.functional.normalize(fused, dim=-1)

    # Cosine similarity (embeddings are normalized, so dot product)
    sims = torch.mv(fused, sentence_emb)

    # Rank by descending similarity
    order = torch.argsort(sims, descending=True)
    return [item.candidates[i].name for i in order]
