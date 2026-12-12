# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\xai\shap_explainer.py
"""Local and global SHAP explanations in original clinical units.

Explainer per model (all report SHAP values in PROBABILITY space, so they can be compared
across models and with LIME):

* Decision Tree, Random Forest -> ``TreeExplainer`` (exact TreeSHAP), interventional,
  ``model_output="probability"``, background = ``xai.background_size`` training rows.
  Tree pipelines have no scaler, so the tree sees imputed raw values and the attributions
  belong directly to the clinical features.
* Logistic Regression, SVM -> ``KernelExplainer`` on the whole pipeline's ``predict_proba``,
  background = k-means summary of the (imputed) training data. With 8 features there are
  only 2^8 - 2 = 254 coalitions; ``kernel_nsamples`` exceeds that, so the coalitions are
  enumerated completely and the values are exact for this background (no sampling noise).
* Logistic Regression additionally -> ``LinearExplainer`` in LOG-ODDS space, shown as a
  secondary, clearly labelled view.

Every explainer explains the full pipeline as a function of the raw patient inputs.
Missing inputs are first filled by the pipeline's own fitted imputer, so SHAP sees exactly
what the model sees. Efficiency (additivity) is checked on every call:
base value + sum(SHAP values) must equal the model output within ``additivity_tolerance``.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from app.core.config import Settings, get_settings
from app.ml.data import validate_patient
from app.ml.pipeline import ALGORITHMS
from app.ml.predict import load_bundle, load_split_artifact

logger = logging.getLogger(__name__)


class ExplanationError(Exception):
    """An explanation could not be computed or failed its additivity check."""


@dataclass
class _Context:
    model_id: str
    algorithm: str
    pipeline: Any
    features: list[str]
    explainer: Any
    kind: str
    linear: Any | None  # LinearExplainer for logistic regression (log-odds view)


_contexts: dict[str, _Context] = {}


def _impute(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply only the pipeline's fitted imputer: raw clinical units, no NaN."""
    return pd.DataFrame(pipeline.named_steps["imputer"].transform(X), columns=X.columns, index=X.index)


def _positive_class(values: Any) -> np.ndarray:
    """Normalise SHAP output to (n_rows, n_features) for the positive class."""
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


def _base_value(expected: Any) -> float:
    expected = np.atleast_1d(np.asarray(expected, dtype=float))
    return float(expected[1] if expected.size == 2 else expected[0])


def _context(algorithm: str | None, settings: Settings) -> _Context:
    bundle = load_bundle(algorithm, settings)
    cached = _contexts.get(bundle["algorithm"])
    if cached and cached.model_id == bundle["model_id"]:
        return cached
    split = load_split_artifact(settings)
    pipeline = bundle["pipeline"]
    features = bundle["feature_names"]
    seed = settings.experiment.random_seed
    train_imputed = _impute(pipeline, split.X_train[features])
    kind = ALGORITHMS[bundle["algorithm"]].explainer
    linear = None
    if kind == "tree":
        background = train_imputed.sample(min(settings.xai.background_size, len(train_imputed)), random_state=seed)
        explainer = shap.TreeExplainer(
            pipeline.named_steps["model"],
            data=background,
            feature_perturbation="interventional",
            model_output="probability",
        )
    else:

        def predict(A: np.ndarray) -> np.ndarray:
            return pipeline.predict_proba(pd.DataFrame(A, columns=features))[:, 1]

        background = shap.kmeans(train_imputed.to_numpy(), settings.xai.kernel_background_k)
        explainer = shap.KernelExplainer(predict, background)
        if bundle["algorithm"] == "logistic_regression":
            scaled_background = pipeline.named_steps["scaler"].transform(train_imputed.to_numpy())
            masker = shap.maskers.Independent(scaled_background, max_samples=settings.xai.background_size)
            linear = shap.LinearExplainer(pipeline.named_steps["model"], masker)
    context = _Context(bundle["model_id"], bundle["algorithm"], pipeline, features, explainer, kind, linear)
    _contexts[bundle["algorithm"]] = context
    return context


def _shap_values(ctx: _Context, X_imputed: pd.DataFrame, settings: Settings) -> tuple[np.ndarray, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if ctx.kind == "tree":
            values = ctx.explainer.shap_values(X_imputed, check_additivity=False)
        else:
            np.random.seed(settings.experiment.random_seed)
            values = ctx.explainer.shap_values(X_imputed.to_numpy(), nsamples=settings.xai.kernel_nsamples, silent=True)
    return _positive_class(values), _base_value(ctx.explainer.expected_value)


def _log_odds_view(ctx: _Context, X_imputed: pd.DataFrame) -> dict:
    scaled = ctx.pipeline.named_steps["scaler"].transform(X_imputed.to_numpy())
    values = np.asarray(ctx.linear.shap_values(scaled))[0]
    base = _base_value(ctx.linear.expected_value)
    output = float(ctx.pipeline.named_steps["model"].decision_function(scaled)[0])
    return {
        "output_space": "log-odds",
        "explainer": "LinearExplainer",
        "base_value": base,
        "model_output": output,
        "additivity_gap": float(abs(base + values.sum() - output)),
        "attributions": dict(zip(ctx.features, values.astype(float).tolist(), strict=True)),
    }


def explain_local(
    features: dict[str, float | None], algorithm: str | None = None, settings: Settings | None = None
) -> dict:
    """SHAP explanation of one patient, in probability space and original units."""
    settings = settings or get_settings()
    started = time.perf_counter()
    ctx = _context(algorithm, settings)
    X_raw, input_warnings = validate_patient(features, settings)
    X_imputed = _impute(ctx.pipeline, X_raw)
    values, base = _shap_values(ctx, X_imputed, settings)
    values = values[0]
    probability = float(ctx.pipeline.predict_proba(X_raw)[0, 1])
    gap = float(abs(base + values.sum() - probability))
    if gap > settings.xai.additivity_tolerance:
        raise ExplanationError(f"SHAP additivity check failed (gap {gap:.2e}); explanation not returned.")

    order = np.argsort(-np.abs(values))
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    specs = settings.data.features
    contributions = [
        {
            "feature": name,
            "value": float(X_imputed.iloc[0][name]),
            "unit": specs[name].unit,
            "imputed": bool(np.isnan(X_raw.iloc[0][name])),
            "attribution": float(values[i]),
            "rank": rank[i],
        }
        for i, name in enumerate(ctx.features)
    ]
    contributions.sort(key=lambda c: c["rank"])
    result = {
        "method": "shap_tree" if ctx.kind == "tree" else "shap_kernel",
        "explainer": "TreeExplainer" if ctx.kind == "tree" else "KernelExplainer",
        "output_space": "probability",
        "model_id": ctx.model_id,
        "algorithm": ctx.algorithm,
        "base_value": base,
        "model_output": probability,
        "additivity_gap": gap,
        "contributions": contributions,
        "warnings": input_warnings,
        "seconds": round(time.perf_counter() - started, 3),
    }
    if ctx.linear is not None:
        result["log_odds"] = _log_odds_view(ctx, X_imputed)
    return result


# --------------------------------------------------------------------------- #
# Global explanations (pre-computed at training time, cached as JSON)
# --------------------------------------------------------------------------- #
def _global_path(algorithm: str, settings: Settings):
    return settings.paths.outputs_dir / "global" / f"{algorithm}.json"


def compute_global(algorithm: str, settings: Settings | None = None) -> dict:
    """SHAP for every test patient + permutation importance; written to outputs/global/<algorithm>.json."""
    settings = settings or get_settings()
    started = time.perf_counter()
    ctx = _context(algorithm, settings)
    split = load_split_artifact(settings)
    X_test = split.X_test[ctx.features]
    X_imputed = _impute(ctx.pipeline, X_test)
    values, base = _shap_values(ctx, X_imputed, settings)
    outputs = ctx.pipeline.predict_proba(X_test)[:, 1]
    gaps = np.abs(base + values.sum(axis=1) - outputs)

    mean_abs = np.abs(values).mean(axis=0)
    ranking = [
        {"feature": ctx.features[i], "mean_abs_shap": float(mean_abs[i]), "rank": r + 1}
        for r, i in enumerate(np.argsort(-mean_abs))
    ]
    perm = permutation_importance(
        ctx.pipeline,
        X_test,
        split.y_test,
        scoring="roc_auc",
        n_repeats=settings.xai.permutation_repeats,
        random_state=settings.experiment.random_seed,
        n_jobs=1,
    )
    points = [
        {
            "feature": f,
            "value": float(X_imputed.iloc[r][f]),
            "imputed": bool(np.isnan(X_test.iloc[r][f])),
            "shap": float(values[r, i]),
        }
        for r in range(len(X_test))
        for i, f in enumerate(ctx.features)
    ]
    top = [entry["feature"] for entry in ranking[: settings.xai.top_k]]
    result = {
        "model_id": ctx.model_id,
        "algorithm": ctx.algorithm,
        "explainer": "TreeExplainer" if ctx.kind == "tree" else "KernelExplainer",
        "output_space": "probability",
        "n_patients": int(len(X_test)),
        "base_value": base,
        "max_additivity_gap": float(gaps.max()),
        "mean_abs_shap": ranking,
        "beeswarm": points,
        "dependence_features": top,
        "permutation_importance": [
            {
                "feature": ctx.features[i],
                "mean_auc_drop": float(perm.importances_mean[i]),
                "sd": float(perm.importances_std[i]),
            }
            for i in np.argsort(-perm.importances_mean)
        ],
        "seconds": round(time.perf_counter() - started, 2),
    }
    path = _global_path(algorithm, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def load_global(algorithm: str | None = None, settings: Settings | None = None) -> dict:
    """Cached global explanation for the current model (recomputed if missing or stale)."""
    settings = settings or get_settings()
    bundle = load_bundle(algorithm, settings)
    path = _global_path(bundle["algorithm"], settings)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("model_id") == bundle["model_id"]:
            return cached
    logger.info("Global explanation for %s missing or stale; recomputing", bundle["algorithm"])
    return compute_global(bundle["algorithm"], settings)


# --------------------------------------------------------------------------- #
# Batch helpers for the explanation-quality experiments
# --------------------------------------------------------------------------- #
def shap_batch(X_raw: pd.DataFrame, algorithm: str, settings: Settings | None = None) -> tuple[np.ndarray, float]:
    """SHAP values (probability scale) for many raw rows with the standard explainer."""
    settings = settings or get_settings()
    ctx = _context(algorithm, settings)
    return _shap_values(ctx, _impute(ctx.pipeline, X_raw[ctx.features]), settings)


def shap_with_resampled_background(
    X_raw: pd.DataFrame, algorithm: str, seed: int, settings: Settings | None = None
) -> np.ndarray:
    """SHAP values when the background data are a bootstrap resample of the training set (RQ2)."""
    settings = settings or get_settings()
    ctx = _context(algorithm, settings)
    split = load_split_artifact(settings)
    train = _impute(ctx.pipeline, split.X_train[ctx.features]).sample(frac=1.0, replace=True, random_state=seed)
    X_imputed = _impute(ctx.pipeline, X_raw[ctx.features])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if ctx.kind == "tree":
            background = train.sample(min(settings.xai.background_size, len(train)), random_state=seed)
            explainer = shap.TreeExplainer(
                ctx.pipeline.named_steps["model"],
                data=background,
                feature_perturbation="interventional",
                model_output="probability",
            )
            values = explainer.shap_values(X_imputed, check_additivity=False)
        else:
            background = shap.kmeans(train.to_numpy(), settings.xai.kernel_background_k)
            explainer = shap.KernelExplainer(ctx.explainer.model.f, background)
            np.random.seed(seed)
            values = explainer.shap_values(X_imputed.to_numpy(), nsamples=settings.xai.kernel_nsamples, silent=True)
    return _positive_class(values)
