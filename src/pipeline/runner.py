"""Pipeline orchestrator: wires phases per ablation config."""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from src.config import Config, PipelineConfig
from src.data.loader import DataItem
from src.models.encoder import SigLIP2Encoder
from src.models.llm import LLMClient
from src.pipeline.baseline import rank_baseline
from src.pipeline.sense import classify_sense, classify_sense_single_step
from src.pipeline.context import generate_context
from src.pipeline.axis import build_semantic_axis
from src.pipeline.projection import compute_projections
from src.pipeline.ranking import rank_with_clustering, rank_by_projection
from src.pipeline.precompute import load_llm_outputs


class PipelineRunner:
    """Orchestrates the ranking pipeline with configurable ablation phases."""

    def __init__(self, config: Config, precomputed_path: Path | None = None):
        self.config = config
        self.encoder = SigLIP2Encoder(config.model)
        self.llm = None
        self._precomputed = None
        if config.pipeline.use_semantic_axis:
            if precomputed_path and precomputed_path.exists():
                self._precomputed = load_llm_outputs(precomputed_path)
                print(f"Loaded {len(self._precomputed)} precomputed LLM outputs")
            else:
                self.llm = LLMClient(config.model)

    def rank_item(self, item: DataItem) -> list[str]:
        """Rank a single data item's candidates."""
        pcfg = self.config.pipeline

        # Phase 0: Baseline only
        if not pcfg.use_semantic_axis:
            return rank_baseline(item, self.encoder, pcfg)

        # Phase 1-2: Use precomputed outputs or call LLM
        key = (item.compound, item.sentence)
        if self._precomputed and key in self._precomputed:
            cached = self._precomputed[key]
            sense = cached["sense"]
            context_text = cached["paraphrase"]
        else:
            if pcfg.sense_mode == "single_step":
                sense = classify_sense_single_step(item.compound, item.sentence, self.llm, item.language)
            else:
                sense = classify_sense(item.compound, item.sentence, self.llm, item.language)
            context_text = generate_context(
                item.compound, item.sentence, sense, self.llm, pcfg.paraphrase_mode, item.language
            )

        # Phase 3: Semantic axis
        v_lit, v_fig, u = build_semantic_axis(
            item.compound, context_text, sense, self.encoder
        )

        # Phase 4: Projection (+ optional distractor detection)
        fused, projections, distractor_idx = compute_projections(
            item, self.encoder, v_lit, u, pcfg
        )

        # Phase 5: Ranking
        if pcfg.use_llm_refinement:
            return rank_with_clustering(
                item, projections, distractor_idx, sense, self.llm,
                use_llm_refinement=True,
            )
        else:
            return rank_by_projection(
                item, projections, sense, distractor_idx
            )

    def run(self, items: list[DataItem], desc: str = "Processing") -> list[list[str]]:
        """Run the pipeline on a list of data items."""
        predictions = []
        for item in tqdm(items, desc=desc):
            pred = self.rank_item(item)
            predictions.append(pred)
        return predictions
