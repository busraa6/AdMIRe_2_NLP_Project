"""Phase 5: Clustering and LLM rank-1 refinement."""

from __future__ import annotations

import torch

from src.data.loader import DataItem
from src.models.llm import LLMClient
from src.pipeline.sense import SenseAnalysis


_RANK1_PROMPT_IDIOMATIC = """You are ranking images by how well they depict an expression's meaning.

Expression: "{compound}"
Context sentence: "{sentence}"

In this sentence, "{compound}" is used in its CONVENTIONAL (idiomatic) meaning — the fixed sense native speakers attach to the multi-word phrase, NOT a compositional reading of the individual words.

A paraphrase of the sentence — with "{compound}" rewritten as its plain conventional meaning — is:
"{paraphrase}"

Visual cues for the correct (idiomatic) reading:
{figurative_cues}

Two candidate images (described by their machine-generated captions):
A) {caption_a}
B) {caption_b}

Which caption better matches the idiomatic meaning above?
Return JSON: {{"choice": "A" or "B"}}"""


_RANK1_PROMPT_LITERAL = """You are ranking images by how well they depict an expression's meaning.

Expression: "{compound}"
Context sentence: "{sentence}"

In this sentence, "{compound}" is used LITERALLY — either compositionally (the words mean what they say individually) or as a metaphorical extension to a different referent — NOT the conventional fixed-expression sense.

Visual cues for the correct (literal / compositional) reading:
{literal_cues}

Two candidate images (described by their machine-generated captions):
A) {caption_a}
B) {caption_b}

Which caption better matches the literal meaning above?
Return JSON: {{"choice": "A" or "B"}}"""


def rank_with_clustering(
    item: DataItem,
    projections: torch.Tensor,
    distractor_idx: int | None,
    sense: SenseAnalysis,
    llm: LLMClient | None,
    use_llm_refinement: bool = True,
    *,
    paraphrase: str = "",
) -> list[str]:
    """Rank candidates using axis projection, clustering, and optional LLM refinement.

    Steps:
    1. Exclude distractor (if detected) → 4 remaining
    2. Sort remaining by projection value
    3. Bottom 2 = literal cluster, Top 2 = figurative cluster
    4. Select cluster matching predicted sense
    5. LLM picks rank 1 from the 2 in selected cluster
    6. Final order: [rank1, rank2, rank3, rank4, distractor]
    """
    n = len(item.candidates)
    indices = list(range(n))

    # Separate distractor
    if distractor_idx is not None:
        remaining = [i for i in indices if i != distractor_idx]
    else:
        remaining = indices[:]

    # Sort remaining by projection (ascending: literal → figurative)
    remaining_sorted = sorted(remaining, key=lambda i: projections[i].item())

    if len(remaining_sorted) >= 4:
        literal_cluster = remaining_sorted[:2]
        figurative_cluster = remaining_sorted[2:]
    else:
        # Fallback: just sort by projection
        literal_cluster = remaining_sorted[: len(remaining_sorted) // 2]
        figurative_cluster = remaining_sorted[len(remaining_sorted) // 2 :]

    # Select matching cluster
    if sense.sense == "idiomatic":
        primary = figurative_cluster
        secondary = literal_cluster
    else:
        primary = literal_cluster
        secondary = figurative_cluster

    # LLM rank-1 refinement within primary cluster
    if use_llm_refinement and llm is not None and len(primary) == 2:
        idx_a, idx_b = primary[0], primary[1]
        if sense.sense == "idiomatic":
            cues_text = "\n".join(f"- {c}" for c in sense.figurative_cues) or "- (none)"
            prompt = _RANK1_PROMPT_IDIOMATIC.format(
                compound=item.compound,
                sentence=item.sentence,
                paraphrase=paraphrase or item.sentence,
                figurative_cues=cues_text,
                caption_a=item.candidates[idx_a].caption,
                caption_b=item.candidates[idx_b].caption,
            )
        else:  # literal — paraphrase is just the original sentence, omit it
            cues_text = "\n".join(f"- {c}" for c in sense.literal_cues) or "- (none)"
            prompt = _RANK1_PROMPT_LITERAL.format(
                compound=item.compound,
                sentence=item.sentence,
                literal_cues=cues_text,
                caption_a=item.candidates[idx_a].caption,
                caption_b=item.candidates[idx_b].caption,
            )
        try:
            result = llm.generate_json(prompt, cache_name="rank1_refine_v2")
            choice = result.get("choice", "A")
            if choice == "B":
                primary = [idx_b, idx_a]
            else:
                primary = [idx_a, idx_b]
        except Exception:
            pass  # Keep original order

    # Order secondary cluster by projection (match sense direction)
    if sense.sense == "idiomatic":
        secondary = sorted(secondary, key=lambda i: projections[i].item(), reverse=True)
    else:
        secondary = sorted(secondary, key=lambda i: projections[i].item())

    # Build final ranking
    ranking = list(primary) + list(secondary)
    if distractor_idx is not None:
        ranking.append(distractor_idx)

    return [item.candidates[i].name for i in ranking]


def rank_by_projection(
    item: DataItem,
    projections: torch.Tensor,
    sense: SenseAnalysis,
    distractor_idx: int | None = None,
) -> list[str]:
    """Simple ranking by axis projection (for axis_only and axis_distractor configs)."""
    indices = list(range(len(item.candidates)))

    if distractor_idx is not None:
        remaining = [i for i in indices if i != distractor_idx]
    else:
        remaining = indices[:]

    # Sort: for idiomatic, higher projection (more figurative) is better
    # For literal, lower projection (more literal) is better
    reverse = sense.sense == "idiomatic"
    ranked = sorted(remaining, key=lambda i: projections[i].item(), reverse=reverse)

    if distractor_idx is not None:
        ranked.append(distractor_idx)

    return [item.candidates[i].name for i in ranked]
