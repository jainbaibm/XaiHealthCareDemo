# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\ml\predict.py
"""Load saved models and predict for one patient."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from app.core.config import Settings, get_settings
from app.ml.data import DataSplit, validate_patient
from app.ml.pipeline import ALGORITHMS

POSITIVE_LABEL = "Higher model-estimated risk"
NEGATIVE_LABEL = "Lower model-estimated risk"

_cache: dict[Path, tuple[float, Any]] = {}


class ModelNotTrainedError(Exception):
    """No trained model (or training summary) exists yet."""


def _load(path: Path) -> Any:
    if not path.exists():
        raise ModelNotTrainedError(f"{path.name} not found. Train first: python -m app.ml.train")
    mtime = path.stat().st_mtime
    cached = _cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    obj = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else joblib.load(path)
    _cache[path] = (mtime, obj)
    return obj


def load_summary(settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    return _load(settings.paths.models_dir / "training_summary.json")


def load_bundle(algorithm: str | None = None, settings: Settings | None = None) -> dict:
    """Model bundle: model_id, algorithm, pipeline, threshold, feature_names, trained_at."""
    settings = settings or get_settings()
    algorithm = algorithm or load_summary(settings)["selected_model"]
    if algorithm not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm '{algorithm}'")
    return _load(settings.paths.models_dir / f"{algorithm}.joblib")


def load_split_artifact(settings: Settings | None = None) -> DataSplit:
    settings = settings or get_settings()
    return _load(settings.paths.models_dir / "split.joblib")


def predict(features: dict[str, float | None], algorithm: str | None = None, settings: Settings | None = None) -> dict:
    """Validate inputs, predict and return probability, class and threshold."""
    settings = settings or get_settings()
    bundle = load_bundle(algorithm, settings)
    X, warnings = validate_patient(features, settings)
    probability = float(bundle["pipeline"].predict_proba(X)[0, 1])
    predicted_class = int(probability >= bundle["threshold"])
    return {
        "model_id": bundle["model_id"],
        "algorithm": bundle["algorithm"],
        "model_name": ALGORITHMS[bundle["algorithm"]].name,
        "probability": probability,
        "threshold": bundle["threshold"],
        "predicted_class": predicted_class,
        "predicted_label": POSITIVE_LABEL if predicted_class else NEGATIVE_LABEL,
        "warnings": warnings,
        "disclaimer": settings.project.disclaimer,
    }
