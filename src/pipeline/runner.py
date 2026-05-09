"""Pipeline orchestrator: wires phases per ablation config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from src.config import Config
from src.data.loader import DataItem
from src.models.encoder import SigLIP2Encoder
from src.models.llm import LLMClient
from src.pipeline.axis import build_semantic_axis
from src.pipeline.baseline import rank_baseline
from src.pipeline.context import generate_context
from src.pipeline.embedding_cache import load_or_compute_split_embeddings
from src.pipeline.precompute import load_llm_outputs
from src.pipeline.projection import compute_projections
from src.pipeline.ranking import rank_by_projection, rank_with_clustering
from src.pipeline.sense import classify_sense, classify_sense_single_step


@dataclass
class _SplitCache:
    """Pre-encoded split-level SigLIP embeddings, keyed by (compound, sentence)."""
    index_by_key: dict[tuple[str, str], int]
    compound_embs: torch.Tensor   # (N, D)
    caption_embs: torch.Tensor    # (N, 5, D)
    image_embs: torch.Tensor      # (N, 5, D)


class PipelineRunner:
    """Orchestrates the ranking pipeline with configurable ablation phases."""

    def __init__(self, config: Config, precomputed_path: Path | None = None):
        self.config = config
        self.encoder = SigLIP2Encoder(config.model)
        self.llm = None
        self._precomputed = None
        self._split_cache: _SplitCache | None = None
        # Phases 3-5 always need LLM outputs; the baseline_paraphrase config
        # also needs them (it uses Phase 2 paraphrase as the query).
        needs_llm_outputs = (
            config.pipeline.use_semantic_axis
            or config.pipeline.baseline_query_mode == "paraphrase"
        )
        if needs_llm_outputs:
            if precomputed_path and precomputed_path.exists():
                self._precomputed = load_llm_outputs(precomputed_path)
                print(f"Loaded {len(self._precomputed)} precomputed LLM outputs")
            else:
                self.llm = LLMClient(config.model)

        # Phase 5 needs a live LLM client even when Phases 1+2 are precomputed.
        # Without this the rank-1 refinement was silently skipping the LLM call.
        if config.pipeline.use_llm_refinement and self.llm is None:
            self.llm = LLMClient(config.model)

    def _warm_split_cache(
        self, items: list[DataItem], pool_label: str | None = None,
    ) -> None:
        """Encode (or load from disk) split-level SigLIP embeddings once.

        If `pool_label` is set (e.g. 'tune', 'heldout'), it overrides the
        per-item language/split for the cache directory — so a pooled run
        gets its own cache dir instead of clashing with single-split caches.
        """
        if not items or not self.config.pipeline.use_semantic_axis:
            return
        if pool_label is not None:
            language, split = "POOL", pool_label
        else:
            language, split = items[0].language, items[0].split
        _, compound_embs, caption_embs, image_embs, source = (
            load_or_compute_split_embeddings(
                items, language, split, self.encoder, self.config.model,
            )
        )
        self._split_cache = _SplitCache(
            index_by_key={(it.compound, it.sentence): i for i, it in enumerate(items)},
            compound_embs=compound_embs,
            caption_embs=caption_embs,
            image_embs=image_embs,
        )
        print(f"SigLIP split cache ({language}/{split}): {source}")

    def _cache_slices(self, item: DataItem):
        """Return (compound_emb, caption_embs, image_embs) for this item, or Nones."""
        if self._split_cache is None:
            return None, None, None
        idx = self._split_cache.index_by_key.get((item.compound, item.sentence))
        if idx is None:
            return None, None, None
        return (
            self._split_cache.compound_embs[idx],
            self._split_cache.caption_embs[idx],
            self._split_cache.image_embs[idx],
        )

    def _resolve_sense_and_paraphrase(self, item: DataItem):
        """Look up Phase 1+2 outputs from the precomputed TSV or call the LLM."""
        key = (item.compound, item.sentence)
        if self._precomputed and key in self._precomputed:
            cached = self._precomputed[key]
            return cached["sense"], cached["paraphrase"]
        pcfg = self.config.pipeline
        if pcfg.sense_mode == "single_step":
            sense = classify_sense_single_step(item.compound, item.sentence, self.llm, item.language)
        else:
            sense = classify_sense(item.compound, item.sentence, self.llm, item.language)
        paraphrase = generate_context(
            item.compound, item.sentence, sense, self.llm, pcfg.paraphrase_mode, item.language,
        )
        return sense, paraphrase

    def rank_item(self, item: DataItem) -> list[str]:
        """Rank a single data item's candidates."""
        pcfg = self.config.pipeline

        # Phase 0: Baseline only
        if not pcfg.use_semantic_axis:
            query_text = None
            if pcfg.baseline_query_mode == "paraphrase":
                _, query_text = self._resolve_sense_and_paraphrase(item)
            return rank_baseline(item, self.encoder, pcfg, query_text=query_text)

        # Phase 1-2: Use precomputed outputs or call LLM
        sense, context_text = self._resolve_sense_and_paraphrase(item)

        compound_emb, caption_embs, image_embs = self._cache_slices(item)

        # Phase 3: Semantic axis (also returns anchor pool when anchor_max is in play)
        need_anchors = (
            pcfg.use_distractor_detection
            and getattr(pcfg, "distractor_mode", "anchor_max") == "anchor_max"
        )
        if need_anchors:
            v_lit, v_fig, u, anchor_embs = build_semantic_axis(
                item.compound, context_text, sense, self.encoder,
                compound_emb=compound_emb, return_anchors=True,
            )
        else:
            v_lit, v_fig, u = build_semantic_axis(
                item.compound, context_text, sense, self.encoder,
                compound_emb=compound_emb,
            )
            anchor_embs = None

        # Phase 4: Projection (+ optional distractor detection)
        fused, projections, distractor_idx = compute_projections(
            item, self.encoder, v_lit, u, pcfg,
            caption_embs=caption_embs,
            image_embs=image_embs,
            anchor_embs=anchor_embs,
        )

        # Oracle override: if requested and gold is available, force the
        # distractor to be the gold rank-5 candidate.
        if pcfg.oracle_distractor and item.expected_order:
            gold_distractor_name = item.expected_order[-1]
            for i, cand in enumerate(item.candidates):
                if cand.name == gold_distractor_name:
                    distractor_idx = i
                    break

        # Phase 5: Ranking
        if pcfg.use_llm_refinement:
            return rank_with_clustering(
                item, projections, distractor_idx, sense, self.llm,
                use_llm_refinement=True,
                paraphrase=context_text,
            )
        return rank_by_projection(item, projections, sense, distractor_idx)

    def run(
        self,
        items: list[DataItem],
        desc: str = "Processing",
        *,
        pool_label: str | None = None,
    ) -> list[list[str]]:
        """Run the pipeline on a list of data items."""
        self._warm_split_cache(items, pool_label=pool_label)
        predictions = []
        for item in tqdm(items, desc=desc):
            predictions.append(self.rank_item(item))
        return predictions
