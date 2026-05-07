"""Phase 3: Semantic axis construction."""

from __future__ import annotations

import torch

from src.models.encoder import SigLIP2Encoder
from src.pipeline.sense import SenseAnalysis


def build_semantic_axis(
    compound: str,
    context_text: str,
    sense: SenseAnalysis,
    encoder: SigLIP2Encoder,
    *,
    compound_emb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the literal-figurative semantic axis.

    If `compound_emb` (shape (D,)) is supplied, the compound is not re-encoded.
    Per-item LLM cues are always encoded fresh (they vary per item).

    Returns:
        (v_lit, v_fig, u) where:
        - v_lit: literal centroid
        - v_fig: figurative centroid
        - u: unit axis direction (v_fig - v_lit normalized)
    """
    extra_lit_texts = sense.literal_exemplars + sense.literal_cues
    extra_lit_embs = encoder.encode_texts(extra_lit_texts) if extra_lit_texts else None

    if compound_emb is None:
        compound_emb = encoder.encode_texts([compound])[0]

    if extra_lit_embs is not None and len(extra_lit_embs) > 0:
        lit_embs = torch.cat([compound_emb.unsqueeze(0), extra_lit_embs], dim=0)
    else:
        lit_embs = compound_emb.unsqueeze(0)
    v_lit = torch.nn.functional.normalize(lit_embs.mean(dim=0, keepdim=True), dim=-1)[0]

    fig_texts = [context_text] + sense.figurative_cues
    fig_embs = encoder.encode_texts(fig_texts)
    v_fig = torch.nn.functional.normalize(fig_embs.mean(dim=0, keepdim=True), dim=-1)[0]

    diff = v_fig - v_lit
    u = diff / (diff.norm() + 1e-8)

    return v_lit, v_fig, u
