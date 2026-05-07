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
    *,
    query_text: str | None = None,
) -> list[str]:
    """Rank candidates by cosine similarity of fused embeddings to query embedding.

    Fusion: x_i = alpha * caption_emb + (1-alpha) * image_emb

    When `query_text` is supplied, it overrides the mode-derived choice. The
    runner uses this for `baseline_query_mode == "paraphrase"` so the literal
    rewrite produced by Phase 2 is used as the query.
    """
    if query_text is None:
        query_text = item.compound if config.baseline_query_mode == "compound" else item.sentence
    sentence_emb = encoder.encode_texts([query_text])[0]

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


def rank_baseline_from_embeddings(
    item: DataItem,
    sentence_emb: torch.Tensor,
    caption_embs: torch.Tensor,
    image_embs: torch.Tensor,
    compound_emb: torch.Tensor | None,
    config: PipelineConfig,
) -> list[str]:
    """Rank candidates using precomputed sentence/caption/image embeddings."""
    query_emb = compound_emb if config.baseline_query_mode == "compound" and compound_emb is not None else sentence_emb
    alpha = config.alpha
    fused = alpha * caption_embs + (1 - alpha) * image_embs
    fused = torch.nn.functional.normalize(fused, dim=-1)
    sims = torch.mv(fused, query_emb)
    order = torch.argsort(sims, descending=True)
    return [item.candidates[i].name for i in order]


def score_baseline_from_embeddings(
    item: DataItem,
    sentence_emb: torch.Tensor,
    caption_embs: torch.Tensor,
    image_embs: torch.Tensor,
    compound_emb: torch.Tensor | None,
    config: PipelineConfig,
) -> list[dict[str, object]]:
    """Return candidate-level baseline scores for one item."""
    query_emb = compound_emb if config.baseline_query_mode == "compound" and compound_emb is not None else sentence_emb
    alpha = config.alpha
    fused = alpha * caption_embs + (1 - alpha) * image_embs
    fused = torch.nn.functional.normalize(fused, dim=-1)
    sims = torch.mv(fused, query_emb)
    order = torch.argsort(sims, descending=True)
    rank_map = {int(idx): rank for rank, idx in enumerate(order.tolist(), start=1)}

    gold_rank_map = {}
    gold_relevance_map = {}
    if item.expected_order:
        for gold_rank, name in enumerate(item.expected_order, start=1):
            gold_rank_map[name] = gold_rank
        for idx, name in enumerate(item.expected_order[:5]):
            gold_relevance_map[name] = 3 if idx == 0 else 1 if idx == 1 else 0

    rows = []
    for idx, candidate in enumerate(item.candidates):
        rows.append(
            {
                "compound": item.compound,
                "sentence": item.sentence,
                "language": item.language,
                "split": item.split,
                "sentence_type": item.sentence_type or "",
                "query_mode": config.baseline_query_mode,
                "alpha": alpha,
                "candidate_name": candidate.name,
                "candidate_caption": candidate.caption,
                "score": float(sims[idx].item()),
                "pred_rank": rank_map[idx],
                "is_top1": 1 if rank_map[idx] == 1 else 0,
                "gold_rank": gold_rank_map.get(candidate.name, ""),
                "gold_relevance": gold_relevance_map.get(candidate.name, ""),
            }
        )
    return rows


def rank_baseline_batch(
    items: list[DataItem],
    sentence_embs: torch.Tensor,
    caption_embs: torch.Tensor,
    image_embs: torch.Tensor,
    compound_embs: torch.Tensor | None,
    config: PipelineConfig,
) -> list[list[str]]:
    """Rank a full split using precomputed embeddings."""
    predictions = []
    compound_iter = compound_embs if compound_embs is not None else [None] * len(items)
    for item, sentence_emb, item_caption_embs, item_image_embs, compound_emb in zip(
        items, sentence_embs, caption_embs, image_embs, compound_iter
    ):
        predictions.append(
            rank_baseline_from_embeddings(
                item,
                sentence_emb.float(),
                item_caption_embs.float(),
                item_image_embs.float(),
                compound_emb.float() if compound_emb is not None else None,
                config,
            )
        )
    return predictions


def score_baseline_batch(
    items: list[DataItem],
    sentence_embs: torch.Tensor,
    caption_embs: torch.Tensor,
    image_embs: torch.Tensor,
    compound_embs: torch.Tensor | None,
    config: PipelineConfig,
) -> list[dict[str, object]]:
    """Return candidate-level baseline scores for a full split."""
    rows = []
    compound_iter = compound_embs if compound_embs is not None else [None] * len(items)
    for item, sentence_emb, item_caption_embs, item_image_embs, compound_emb in zip(
        items, sentence_embs, caption_embs, image_embs, compound_iter
    ):
        rows.extend(
            score_baseline_from_embeddings(
                item,
                sentence_emb.float(),
                item_caption_embs.float(),
                item_image_embs.float(),
                compound_emb.float() if compound_emb is not None else None,
                config,
            )
        )
    return rows
