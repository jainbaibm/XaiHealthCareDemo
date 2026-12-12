# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\ml\train.py
"""Train, compare and select the models. One command does everything:

    python -m app.ml.train                 # all four models
    python -m app.ml.train --models random_forest logistic_regression
    python -m app.ml.train --skip-global   # skip the global-explanation cache (faster)

Protocol (all on the training split; the test split is used once, at the end):
1. Repeated stratified k-fold CV (config: cv_folds x cv_repeats) -> metrics as mean +/- SD.
2. Out-of-fold probabilities pooled over repeats -> recall-first decision threshold.
3. Recall-first model selection across models (app.ml.evaluate.select_model).
4. Refit each pipeline on the full training split; evaluate once on the test split
   at the chosen threshold, with bootstrap 95% CIs.
5. Save models/<algorithm>.joblib, models/split.joblib and models/training_summary.json,
   and pre-compute global SHAP + permutation importance into outputs/global/.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
import uuid
from datetime import UTC, datetime
from importlib.metadata import version

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.ml.data import DataSplit, download_pima, load_split
from app.ml.evaluate import (
    bootstrap_ci,
    choose_threshold,
    mean_sd,
    metrics_at_threshold,
    reliability_curve,
    select_model,
)
from app.ml.pipeline import ALGORITHMS, build_pipeline

logger = logging.getLogger(__name__)
LIBRARIES = ["numpy", "pandas", "scikit-learn", "shap", "lime", "fastapi"]


def library_versions() -> dict[str, str]:
    return {"python": platform.python_version(), **{lib: version(lib) for lib in LIBRARIES}}


def cross_validate(key: str, split: DataSplit, settings: Settings) -> dict:
    """Repeated stratified CV. Returns fold metrics (threshold 0.5 and chosen) and OOF predictions."""
    exp = settings.experiment
    cv = RepeatedStratifiedKFold(n_splits=exp.cv_folds, n_repeats=exp.cv_repeats, random_state=exp.random_seed)
    X, y = split.X_train, split.y_train.to_numpy()
    oof = np.zeros((exp.cv_repeats, len(y)))
    fold_probs: list[tuple[np.ndarray, np.ndarray]] = []
    for i, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        model = clone(build_pipeline(key, settings)).fit(X.iloc[train_idx], y[train_idx])
        prob = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[i // exp.cv_folds, val_idx] = prob
        fold_probs.append((y[val_idx], prob))
    pooled_y = np.tile(y, exp.cv_repeats)
    choice = choose_threshold(pooled_y, oof.ravel(), settings.selection.min_recall, settings.selection.min_precision)
    return {
        "threshold": choice.to_dict(),
        "cv": mean_sd([metrics_at_threshold(yt, p, choice.threshold) for yt, p in fold_probs]),
        "cv_at_0_5": mean_sd([metrics_at_threshold(yt, p, 0.5) for yt, p in fold_probs]),
        "n_folds": len(fold_probs),
    }


def train_all(models: list[str] | None = None, settings: Settings | None = None, compute_global: bool = True) -> dict:
    settings = settings or get_settings()
    setup_logging()
    settings.ensure_directories()
    download_pima(settings)
    split = load_split(settings)
    models = models or list(ALGORITHMS)
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    joblib.dump(split, settings.paths.models_dir / "split.joblib")

    results: dict[str, dict] = {}
    for key in models:
        started = time.perf_counter()
        logger.info("Cross-validating %s", key)
        result = cross_validate(key, split, settings)
        pipeline = build_pipeline(key, settings).fit(split.X_train, split.y_train)
        model = pipeline.named_steps["model"]
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1  # single-patient predictions are faster without thread start-up
        test_prob = pipeline.predict_proba(split.X_test)[:, 1]
        threshold = result["threshold"]["threshold"]
        result["test"] = metrics_at_threshold(split.y_test, test_prob, threshold)
        result["test_ci95"] = bootstrap_ci(split.y_test, test_prob, threshold, seed=settings.experiment.random_seed)
        result["test_reliability"] = reliability_curve(split.y_test, test_prob)
        result["model_id"] = str(uuid.uuid4())
        result["algorithm"] = key
        result["name"] = ALGORITHMS[key].name
        result["params"] = dict(getattr(settings.models, key))
        result["fit_seconds"] = round(time.perf_counter() - started, 2)
        result["file"] = f"{key}.joblib"
        joblib.dump(
            {
                "model_id": result["model_id"],
                "algorithm": key,
                "pipeline": pipeline,
                "threshold": threshold,
                "feature_names": settings.data.feature_names,
                "trained_at": trained_at,
            },
            settings.paths.models_dir / result["file"],
        )
        results[key] = result

    selected, reason = select_model(results, settings.selection.tie_tolerance)
    summary = {
        "trained_at": trained_at,
        "dataset": {"file": settings.data.dataset_file, **split.summary, "cleaning": split.cleaning.to_dict()},
        "config": {
            "experiment": settings.experiment.model_dump(),
            "selection": settings.selection.model_dump(),
        },
        "notes": [
            "CV threshold metrics are computed at a threshold chosen on the same out-of-fold predictions, so they are "
            "slightly optimistic; the test-set metrics are the unbiased check.",
            "Hyper-parameters are fixed in config.yaml (not tuned).",
        ],
        "selected_model": selected,
        "selection_reason": reason,
        "models": results,
        "versions": library_versions(),
    }
    (settings.paths.models_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Selected %s: %s", selected, reason)

    if compute_global:
        from app.xai.shap_explainer import compute_global  # imported late: training works without SHAP loaded

        for key in models:
            started = time.perf_counter()
            compute_global(key, settings)
            logger.info("Global explanation for %s cached in %.1fs", key, time.perf_counter() - started)
    return summary


def format_table(summary: dict) -> str:
    cols = ["recall", "fnr", "precision", "f1", "accuracy", "roc_auc", "pr_auc", "brier"]
    lines = [
        f"{'model':<22}{'thr':>6}{'elig':>6} | CV mean +/- SD at chosen threshold (5x5 repeated stratified CV)",
        f"{'':<34} | " + "".join(f"{c:>16}" for c in cols),
    ]
    for key, r in summary["models"].items():
        mark = "*" if key == summary["selected_model"] else " "
        lines.append(
            f"{mark}{r['name'][:21]:<21}{r['threshold']['threshold']:>6.2f}{('yes' if r['threshold']['eligible'] else 'no'):>6} | "
            + "".join(f"{r['cv'][c]['mean']:>8.3f} +/- {r['cv'][c]['sd']:.3f}" for c in cols)
        )
    lines.append("")
    lines.append(
        f"{'TEST SET (n=' + str(summary['dataset']['n_test']) + ')':<34} | " + "".join(f"{c:>16}" for c in cols)
    )
    for r in summary["models"].values():
        lines.append(f"{' ' + r['name'][:21]:<34} | " + "".join(f"{r['test'][c]:>16.3f}" for c in cols))
    lines.append("")
    lines.append(f"* Selected: {summary['selected_model']}. {summary['selection_reason']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train, compare and select diabetes risk models.")
    parser.add_argument("--models", nargs="+", choices=sorted(ALGORITHMS), help="subset of models (default: all)")
    parser.add_argument("--skip-global", action="store_true", help="do not pre-compute global explanations")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    summary = train_all(args.models, compute_global=not args.skip_global)
    print()
    print(format_table(summary))
    print(f"\nDone in {time.perf_counter() - started:.0f}s. Summary: models/training_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
