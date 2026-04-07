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
    primary_llm: str = "gemini"
    gemini_model: str = "gemini-3-flash-preview"
    openai_model: str = "gpt-5.2"
    temperature: float | None = None
    openai_reasoning_effort: str | None = "none"


@dataclass
class PipelineConfig:
    alpha: float = 0.5  # caption vs image fusion weight
    beta: float = 0.5  # residual vs pairwise distance for distractor
    baseline_query_mode: str = "sentence"
    sense_mode: str = "two_step"
    paraphrase_mode: str = "two_step"
    use_semantic_axis: bool = True
    use_distractor_detection: bool = True
    use_llm_refinement: bool = True


ABLATION_CONFIGS = {
    "baseline": PipelineConfig(
        use_semantic_axis=False,
        use_distractor_detection=False,
        use_llm_refinement=False,
    ),
    "axis_only": PipelineConfig(
        use_semantic_axis=True,
        use_distractor_detection=False,
        use_llm_refinement=False,
    ),
    "axis_distractor": PipelineConfig(
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=False,
    ),
    "full": PipelineConfig(
        use_semantic_axis=True,
        use_distractor_detection=True,
        use_llm_refinement=True,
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
