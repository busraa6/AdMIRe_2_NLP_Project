"""Evaluation metrics: nDCG@5 and Top-1 accuracy."""

from __future__ import annotations

import math


# Relevance gains for positions 1-5 in the gold ranking
_RELEVANCE = [3, 1, 0, 0, 0]


def _dcg(relevances: list[float]) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))


def ndcg_at_5(predicted: list[str], gold: list[str]) -> float:
    """Compute nDCG@5 with relevance vector [3, 1, 0, 0, 0].

    Args:
        predicted: Predicted ranking (list of image filenames, best first).
        gold: Gold ranking (list of image filenames, best first).
    """
    # Map gold image name → relevance
    rel_map = {img: _RELEVANCE[i] for i, img in enumerate(gold)}

    # Predicted relevances
    pred_rels = [rel_map.get(img, 0) for img in predicted[:5]]

    dcg = _dcg(pred_rels)
    ideal_dcg = _dcg(sorted(pred_rels, reverse=True))

    if ideal_dcg == 0:
        return 0.0
    return dcg / ideal_dcg


def top1_accuracy(predicted: list[str], gold: list[str]) -> float:
    """1.0 if predicted[0] == gold[0], else 0.0."""
    return 1.0 if predicted[0] == gold[0] else 0.0


def evaluate_predictions(
    predictions: list[list[str]],
    golds: list[list[str]],
) -> dict[str, float]:
    """Compute aggregate metrics over a list of predictions."""
    ndcgs = []
    top1s = []
    for pred, gold in zip(predictions, golds):
        ndcgs.append(ndcg_at_5(pred, gold))
        top1s.append(top1_accuracy(pred, gold))

    return {
        "ndcg_at_5": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
        "top1_accuracy": sum(top1s) / len(top1s) if top1s else 0.0,
        "n_items": len(predictions),
    }
