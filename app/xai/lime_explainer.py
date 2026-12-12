# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\xai\lime_explainer.py
"""LIME explanations (comparison method).

LIME fits a weighted linear surrogate around one patient from perturbed samples. Settings:
* Perturbations are drawn from the imputed training data (raw clinical units), and the model is
  queried through the full pipeline, so LIME and SHAP explain the same function.
* ``discretize_continuous=False``: each weight is the slope of the surrogate on the standardised
  feature, multiplied here by the patient's standardised value to give a per-feature contribution
  to the surrogate prediction. This makes LIME weights comparable in sign and size to SHAP values
  (both "how much did this feature move the output"). LIME's quartile-binned default would instead
  explain bin membership, which has no SHAP counterpart.
* Output space: probability of the positive class.
LIME is stochastic: results depend on the random seed (measured in RQ2).
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

from app.core.config import Settings, get_settings
from app.ml.data import validate_patient
from app.ml.predict import load_bundle, load_split_artifact


@dataclass
class _LimeContext:
    model_id: str
    algorithm: str
    pipeline: Any
    features: list[str]
    train: np.ndarray
    mean: np.ndarray
    scale: np.ndarray


_contexts: dict[str, _LimeContext] = {}


def _context(algorithm: str | None, settings: Settings) -> _LimeContext:
    bundle = load_bundle(algorithm, settings)
    cached = _contexts.get(bundle["algorithm"])
    if cached and cached.model_id == bundle["model_id"]:
        return cached
    pipeline, features = bundle["pipeline"], bundle["feature_names"]
    split = load_split_artifact(settings)
    train = pipeline.named_steps["imputer"].transform(split.X_train[features])
    ctx = _LimeContext(
        bundle["model_id"], bundle["algorithm"], pipeline, features, train, train.mean(axis=0), train.std(axis=0)
    )
    _contexts[bundle["algorithm"]] = ctx
    return ctx


def lime_values(X_raw: pd.DataFrame, algorithm: str, seed: int, settings: Settings | None = None) -> np.ndarray:
    """LIME contributions (rows x features), probability scale, for raw rows."""
    settings = settings or get_settings()
    ctx = _context(algorithm, settings)
    X_imputed = ctx.pipeline.named_steps["imputer"].transform(X_raw[ctx.features])

    def predict(A: np.ndarray) -> np.ndarray:
        return ctx.pipeline.predict_proba(pd.DataFrame(A, columns=ctx.features))

    explainer = LimeTabularExplainer(
        ctx.train,
        feature_names=ctx.features,
        class_names=["negative", "positive"],
        mode="classification",
        discretize_continuous=False,
        kernel_width=settings.xai.lime_kernel_width,
        random_state=seed,
    )
    out = np.zeros((len(X_imputed), len(ctx.features)))
    z = (X_imputed - ctx.mean) / ctx.scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for r, row in enumerate(X_imputed):
            exp = explainer.explain_instance(
                row, predict, labels=(1,), num_features=len(ctx.features), num_samples=settings.xai.lime_num_samples
            )
            for i, weight in exp.as_map()[1]:
                out[r, i] = weight * z[r, i]
    return out


def explain_lime(
    features: dict[str, float | None], algorithm: str | None = None, settings: Settings | None = None
) -> dict:
    """LIME explanation of one patient, in the same shape as the SHAP explanation."""
    settings = settings or get_settings()
    started = time.perf_counter()
    ctx = _context(algorithm, settings)
    X_raw, input_warnings = validate_patient(features, settings)
    values = lime_values(X_raw, ctx.algorithm, settings.experiment.random_seed, settings)[0]
    X_imputed = ctx.pipeline.named_steps["imputer"].transform(X_raw[ctx.features])[0]
    order = np.argsort(-np.abs(values))
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    specs = settings.data.features
    contributions = sorted(
        (
            {
                "feature": name,
                "value": float(X_imputed[i]),
                "unit": specs[name].unit,
                "imputed": bool(np.isnan(X_raw.iloc[0][name])),
                "attribution": float(values[i]),
                "rank": rank[i],
            }
            for i, name in enumerate(ctx.features)
        ),
        key=lambda c: c["rank"],
    )
    return {
        "method": "lime",
        "explainer": "LimeTabularExplainer",
        "output_space": "probability (local linear surrogate)",
        "model_id": ctx.model_id,
        "algorithm": ctx.algorithm,
        "model_output": float(ctx.pipeline.predict_proba(X_raw)[0, 1]),
        "contributions": contributions,
        "num_samples": settings.xai.lime_num_samples,
        "seed": settings.experiment.random_seed,
        "warnings": input_warnings,
        "seconds": round(time.perf_counter() - started, 3),
    }
