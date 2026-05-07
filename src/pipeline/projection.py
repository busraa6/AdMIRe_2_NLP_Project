"""Phase 4: Projection onto semantic axis and distractor detection."""

from __future__ import annotations

import torch

from src.config import PipelineConfig
from src.data.loader import DataItem
from src.models.encoder import SigLIP2Encoder


def compute_projection_state(
    item: DataItem,
    encoder: SigLIP2Encoder,
    v_lit: torch.Tensor,
    u: torch.Tensor,
    alpha: float,
    *,
    caption_embs: torch.Tensor | None = None,
    image_embs: torch.Tensor | None = None,
) -> dict:
    """Compute β-independent per-item state (fused, projections, residuals, pairwise).

    Used by the β sweep to avoid recomputing this work for each β value.
    Returns a dict with tensors of shape (5,) (or (5, D) for fused).
    """
    if caption_embs is None:
        captions = [c.caption for c in item.candidates]
        caption_embs = encoder.encode_texts(captions)
    if image_embs is None:
        image_embs = encoder.encode_image_paths([c.image_path for c in item.candidates])

    fused = alpha * caption_embs + (1 - alpha) * image_embs
    fused = torch.nn.functional.normalize(fused, dim=-1)

    centered = fused - v_lit.unsqueeze(0)
    projections = torch.mv(centered, u)

    proj_on_axis = projections.unsqueeze(1) * u.unsqueeze(0)
    residuals = (centered - proj_on_axis).norm(dim=-1)

    pairwise = torch.zeros(5)
    for i in range(5):
        dists = (fused - fused[i].unsqueeze(0)).norm(dim=-1)
        pairwise[i] = dists.sum() / 4.0

    return {
        "fused": fused,
        "projections": projections,
        "residuals": residuals,
        "pairwise": pairwise,
    }


def pick_distractor_axis_residual_pairwise(state: dict, beta: float) -> int:
    """Distractor = argmax_i [β·r_i + (1-β)·m_i]."""
    d = beta * state["residuals"] + (1 - beta) * state["pairwise"]
    return int(d.argmax())


def pick_distractor_anchor_max(image_embs: torch.Tensor, anchor_embs: torch.Tensor) -> int:
    """Distractor = candidate with the lowest best-anchor cosine similarity.

    Both inputs are assumed L2-normalized (SigLIP outputs are). Cosine sim ≡ dot.
    """
    sims = image_embs @ anchor_embs.T          # (5, K)
    best = sims.max(dim=1).values              # (5,)
    d = 1.0 - best                             # higher = more distractor-like
    return int(d.argmax())


def pick_distractor_anchor_mean(image_embs: torch.Tensor, anchor_embs: torch.Tensor) -> int:
    """Distractor = candidate with the lowest *mean* anchor cosine similarity.

    Penalizes candidates that don't match the anchor cloud on average, rather
    than just on a single best match. May over-penalize correct candidates
    that only match their own sense's anchors.
    """
    sims = image_embs @ anchor_embs.T          # (5, K)
    mean_sim = sims.mean(dim=1)                # (5,)
    d = 1.0 - mean_sim
    return int(d.argmax())


def compute_projections(
    item: DataItem,
    encoder: SigLIP2Encoder,
    v_lit: torch.Tensor,
    u: torch.Tensor,
    config: PipelineConfig,
    *,
    caption_embs: torch.Tensor | None = None,
    image_embs: torch.Tensor | None = None,
    anchor_embs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int | None]:
    """Compute axis projections and optionally detect distractor.

    If `caption_embs` / `image_embs` (each shape (5, D)) are supplied, the
    encoder is skipped for that modality.

    Distractor detection mode is chosen by `config.distractor_mode`:
        "axis_residual" — d_i = β·r_i + (1-β)·m_i (current default)
        "anchor_max"    — d_i = 1 - max_k cos(image_i, anchor_k)
                           Requires `anchor_embs` (shape (K, D)).

    Returns:
        (fused_embs, projections, distractor_idx)
    """
    state = compute_projection_state(
        item, encoder, v_lit, u, config.alpha,
        caption_embs=caption_embs, image_embs=image_embs,
    )

    distractor_idx: int | None = None
    if config.use_distractor_detection:
        mode = getattr(config, "distractor_mode", "axis_residual")
        if mode in ("anchor_max", "anchor_mean"):
            if anchor_embs is None:
                raise ValueError(f"distractor_mode='{mode}' requires anchor_embs")
            cand_embs = image_embs if image_embs is not None else state["fused"]
            picker = pick_distractor_anchor_max if mode == "anchor_max" else pick_distractor_anchor_mean
            distractor_idx = picker(cand_embs, anchor_embs)
        else:  # "axis_residual"
            distractor_idx = pick_distractor_axis_residual_pairwise(state, config.beta)

    return state["fused"], state["projections"], distractor_idx
