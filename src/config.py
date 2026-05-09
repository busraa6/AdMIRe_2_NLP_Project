"""Configuration dataclasses for the AdMIRe 2 pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    data_root: Path = Path("data")

    def en_dir(self, split: str) -> Path:
        mapping = {
            "train": "AdMIRe Subtask A Train/train",
            "dev": "AdMIRe Subtask A Dev (Labelled)/dev",
            "test": "AdMIRe Subtask A Test (Labelled)/test",
            "xeval": "AdMIRe Subtask A Extended Evaluation (Labelled)/xeval",
        }
        return self.data_root / "SubtaskA" / "EN" / mapping[split]

    def pt_dir(self, split: str) -> Path:
        mapping = {
            "train": "AdMIRe Subtask A PT Train/train",
            "dev": "AdMIRe Subtask A PT Dev (Labelled)/dev",
            "test": "AdMIRe Subtask A PT Test (Labelled)/test",
            "xeval": "AdMIRe Subtask A PT Extended Evaluation (Labelled)/xeval",
        }
        return self.data_root / "SubtaskA" / "PT" / mapping[split]

    def test_languages(self) -> list[str]:
        test_dir = self.data_root / "test"
        return sorted(
            d.name
            for d in test_dir.iterdir()
            if d.is_dir() and d.name != "admire_file"
        )


@dataclass
class ModelConfig:
    siglip_model: str = "google/siglip2-so400m-patch14-384"
    device: str = "cuda"
    dtype: str = "float16"
    batch_size: int = 8
    primary_llm: str = "openai"
    gemini_model: str = "gemini-3-flash-preview"
    openai_model: str = "gpt-5.2"
    temperature: float | None = None
    openai_reasoning_effort: str | None = "none"


@dataclass
class PipelineConfig:
    alpha: float = 0.5  # caption vs image fusion weight
    beta: float = 1.0  # distractor: weight on orthogonal residual (1.0 = residual only;
                        # tune sweep showed pairwise-distance term hurts on Midjourney sets)
    baseline_query_mode: str = "sentence"
    sense_mode: str = "single_step"
    paraphrase_mode: str = "single_step"
    use_semantic_axis: bool = True
    use_distractor_detection: bool = True
    use_llm_refinement: bool = True
    # Distractor scoring strategy for Phase 4:
    #   "anchor_max"    — d_i = 1 - max cos(image_i, anchor_k)  over the full
    #                     LLM-anchor pool (compound + cues + paraphrase + exemplars).
    #                     Default — beats axis_residual on tune pool DistAcc + nDCG.
    #   "axis_residual" — d_i = β·r_i + (1-β)·m_i  (legacy, kept for comparison)
    distractor_mode: str = "anchor_max"
    # When True and gold rank-5 is available, force the distractor to the gold
    # rank-5 candidate (oracle / upper bound). Used to isolate whether Phase 4
    # detection accuracy is the bottleneck vs the axis ranking itself.
    oracle_distractor: bool = False


ABLATION_CONFIGS = {
    # Phase 0, image-only: original sentence query, image embeddings only.
    "baseline": PipelineConfig(
        alpha=0.0,
        baseline_query_mode="sentence",
        use_semantic_axis=False,
        use_distractor_detection=False,
        use_llm_refinement=False,
    ),
    # Phase 0, 50/50 caption-image fusion: same baseline but α=0.5 to quantify
    # the cost of mixing machine-generated captions into the candidate vector.
    "baseline_mix": PipelineConfig(
        alpha=0.5,
        baseline_query_mode="sentence",
        use_semantic_axis=False,
        use_distractor_detection=False,
        use_llm_refinement=False,
    ),
    # Phase 0, strong: paraphrase query (only when sense=idiomatic), image-only.
    # This is the apples-to-apples baseline for the axis pipeline.
    "baseline_paraphrase": PipelineConfig(
        alpha=0.0,
        baseline_query_mode="paraphrase",
        use_semantic_axis=False,
        use_distractor_detection=False,
        use_llm_refinement=False,
    ),
    # Phases 0-3: build literal-figurative axis, rank by projection. α=0 (image-only).
    "axis_only": PipelineConfig(
        alpha=0.0,
        use_semantic_axis=True,
        use_distractor_detection=False,
        use_llm_refinement=False,
    ),
    # Phases 0-4: anchor_max distractor demoted to rank 5.
    "axis_distractor": PipelineConfig(
        alpha=0.0,
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=False,
        distractor_mode="anchor_max",
    ),
    # Legacy comparison: same as axis_distractor but using the old axis_residual
    # (β=1.0) Phase 4 formula. Kept so the residual-vs-anchor delta stays visible
    # in the ablation table.
    "axis_distractor_residual": PipelineConfig(
        alpha=0.0,
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=False,
        distractor_mode="axis_residual",
    ),
    # Phases 0-5: + LLM refinement on the top cluster.
    "full": PipelineConfig(
        alpha=0.0,
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=True,
        distractor_mode="anchor_max",
    ),
    # Oracle: distractor forced to gold rank-5. Upper bound for axis_distractor.
    "axis_distractor_oracle": PipelineConfig(
        alpha=0.0,
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=False,
        oracle_distractor=True,
    ),
    # Oracle: distractor forced to gold rank-5 + LLM refinement. Upper bound for full.
    "full_oracle": PipelineConfig(
        alpha=0.0,
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=True,
        oracle_distractor=True,
    ),
}


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        cfg = cls()
        if "data" in raw:
            cfg.data = DataConfig(data_root=Path(raw["data"].get("data_root", "data")))
        if "model" in raw:
            for k, v in raw["model"].items():
                setattr(cfg.model, k, v)
        if "pipeline" in raw:
            for k, v in raw["pipeline"].items():
                setattr(cfg.pipeline, k, v)
        return cfg
