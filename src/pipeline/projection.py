"""Phase 4: Projection onto semantic axis and distractor detection."""

from __future__ import annotations

import torch

from src.config import PipelineConfig
from src.data.loader import DataItem
from src.models.encoder import SigLIP2Encoder


def compute_projections(
    item: DataItem,
    encoder: SigLIP2Encoder,
    v_lit: torch.Tensor,
    u: torch.Tensor,
    config: PipelineConfig,
    *,
    caption_embs: torch.Tensor | None = None,
    image_embs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int | None]:
    """Compute axis projections and optionally detect distractor.

    If `caption_embs` / `image_embs` (each shape (5, D)) are supplied, the
    encoder is skipped for that modality. This is the main hot-path the
    runner avoids by passing in cached split-level embeddings.

    Returns:
        (fused_embs, projections, distractor_idx)
        - fused_embs: (5, D) fused candidate embeddings
        - projections: (5,) scalar projections onto the axis
        - distractor_idx: index of the detected distractor (or None)
    """
    alpha = config.alpha

    if caption_embs is None:
        captions = [c.caption for c in item.candidates]
        caption_embs = encoder.encode_texts(captions)
    if image_embs is None:
        image_embs = encoder.encode_image_paths([c.image_path for c in item.candidates])

    # Fuse
    fused = alpha * caption_embs + (1 - alpha) * image_embs
    fused = torch.nn.functional.normalize(fused, dim=-1)

    # Project onto axis: t_i = <x_i - v_lit, u>
    centered = fused - v_lit.unsqueeze(0)
    projections = torch.mv(centered, u)

    # Distractor detection
    distractor_idx = None
    if config.use_distractor_detection:
        beta = config.beta

        # Orthogonal residual: r_i = ||(x_i - v_lit) - t_i * u||
        proj_on_axis = projections.unsqueeze(1) * u.unsqueeze(0)
        residuals = (centered - proj_on_axis).norm(dim=-1)

        # Pairwise distance: m_i = (1/4) * sum_{j!=i} ||x_i - x_j||
        pairwise = torch.zeros(5)
        for i in range(5):
            dists = (fused - fused[i].unsqueeze(0)).norm(dim=-1)
            pairwise[i] = dists.sum() / 4.0  # sum over j!=i (dist to self is 0)

        # Distractor score
        d_scores = beta * residuals + (1 - beta) * pairwise
        distractor_idx = int(d_scores.argmax())

    return fused, projections, distractor_idx
