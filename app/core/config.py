# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\core\config.py
"""Typed application settings.

Experimental parameters come from ``config.yaml`` and secrets / machine settings from
``.env`` (environment variables prefixed ``XAI_``). Environment variables override YAML.
All relative paths are resolved against the project root, so commands work from any folder.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProjectSettings(BaseModel):
    title: str
    disclaimer: str


class PathSettings(BaseModel):
    data_dir: Path
    models_dir: Path
    outputs_dir: Path
    logs_dir: Path
    workbook: Path

    @model_validator(mode="after")
    def _absolute(self) -> PathSettings:
        for name in ("data_dir", "models_dir", "outputs_dir", "logs_dir", "workbook"):
            value = getattr(self, name)
            if not value.is_absolute():
                setattr(self, name, PROJECT_ROOT / value)
        return self


class FeatureSpec(BaseModel):
    unit: str
    min: float
    max: float
    description: str

    @model_validator(mode="after")
    def _range(self) -> FeatureSpec:
        if self.min >= self.max:
            raise ValueError(f"min ({self.min}) must be below max ({self.max})")
        return self


class DataSettings(BaseModel):
    dataset_file: str
    source_url: str
    target: str
    positive_label: str
    negative_label: str
    zero_as_missing: list[str]
    features: dict[str, FeatureSpec]

    @property
    def feature_names(self) -> list[str]:
        return list(self.features)

    @model_validator(mode="after")
    def _known_columns(self) -> DataSettings:
        unknown = set(self.zero_as_missing) - set(self.features)
        if unknown:
            raise ValueError(f"zero_as_missing lists unknown features: {sorted(unknown)}")
        return self


class ExperimentSettings(BaseModel):
    random_seed: int = 42
    test_size: float = Field(0.2, gt=0.05, lt=0.5)
    cv_folds: int = Field(5, ge=2, le=10)
    cv_repeats: int = Field(5, ge=1, le=20)
    impute_strategy: Literal["median", "mean"] = "median"
    class_weight: Literal["balanced"] | None = "balanced"


class SelectionSettings(BaseModel):
    min_recall: float = Field(0.80, gt=0, le=1)
    min_precision: float = Field(0.50, gt=0, le=1)
    tie_tolerance: float = Field(0.01, ge=0, lt=0.2)


class ModelSettings(BaseModel):
    logistic_regression: dict = Field(default_factory=dict)
    decision_tree: dict = Field(default_factory=dict)
    random_forest: dict = Field(default_factory=dict)
    svm: dict = Field(default_factory=dict)


class XaiSettings(BaseModel):
    background_size: int = Field(100, ge=10)
    kernel_background_k: int = Field(25, ge=5)
    kernel_nsamples: int = Field(1000, ge=100)
    additivity_tolerance: float = 1e-3
    permutation_repeats: int = Field(20, ge=1)
    top_k: int = Field(3, ge=1)
    lime_num_samples: int = Field(5000, ge=500)
    lime_kernel_width: float | None = None  # None = LIME default 0.75 * sqrt(n_features)


class ResearchSettings(BaseModel):
    """Parameters of the explanation-quality experiments (RQ1-RQ3)."""

    stability_patients: int = Field(30, ge=5)
    stability_seeds: int = Field(5, ge=2)
    perturbation_scale: float = Field(0.05, gt=0)  # noise SD as a fraction of each feature's training SD
    perturbation_repeats: int = Field(10, ge=2)
    random_order_repeats: int = Field(50, ge=5)
    alpha: float = Field(0.05, gt=0, lt=1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="XAI_",
        env_file=PROJECT_ROOT / ".env",
        env_nested_delimiter="__",
        yaml_file=PROJECT_ROOT / "config.yaml",
        extra="ignore",
    )

    project: ProjectSettings
    paths: PathSettings
    data: DataSettings
    experiment: ExperimentSettings
    selection: SelectionSettings
    models: ModelSettings
    xai: XaiSettings
    research: ResearchSettings = Field(default_factory=ResearchSettings)
    secret_key: str = ""  # empty -> a random key per run (logins reset on restart)
    researcher_password: str = ""
    demo_password: str = ""
    log_level: str = "INFO"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: explicit arguments > environment > .env > config.yaml
        return (init_settings, env_settings, dotenv_settings, YamlConfigSettingsSource(settings_cls))

    @property
    def dataset_path(self) -> Path:
        return self.paths.data_dir / self.data.dataset_file

    def ensure_directories(self) -> None:
        for directory in (self.paths.data_dir, self.paths.models_dir, self.paths.outputs_dir, self.paths.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process (tests may call ``get_settings.cache_clear()``)."""
    return Settings()
