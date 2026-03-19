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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the literal-figurative semantic axis.

    Returns:
        (v_lit, v_fig, u) where:
        - v_lit: literal centroid
        - v_fig: figurative centroid
        - u: unit axis direction (v_fig - v_lit normalized)
    """
    # Literal anchors: PIE + literal exemplars + literal cues
    literal_texts = [compound] + sense.literal_exemplars + sense.literal_cues
    lit_embs = encoder.encode_texts(literal_texts)
    v_lit = torch.nn.functional.normalize(lit_embs.mean(dim=0, keepdim=True), dim=-1)[0]

    # Figurative anchors: paraphrase/context + figurative cues
    fig_texts = [context_text] + sense.figurative_cues
    fig_embs = encoder.encode_texts(fig_texts)
    v_fig = torch.nn.functional.normalize(fig_embs.mean(dim=0, keepdim=True), dim=-1)[0]

    # Axis direction
    diff = v_fig - v_lit
    u = diff / (diff.norm() + 1e-8)

    return v_lit, v_fig, u
