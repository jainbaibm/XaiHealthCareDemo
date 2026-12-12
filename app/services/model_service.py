# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\model_service.py
"""Read-only views of the dataset and the trained models."""

from __future__ import annotations

from app.core.config import Settings
from app.ml.data import clean, load_raw
from app.ml.pipeline import ALGORITHMS
from app.ml.predict import load_summary


def dataset_summary(settings: Settings) -> dict:
    raw = load_raw(settings)
    cleaned, report = clean(raw, settings)
    target = cleaned[settings.data.target]
    return {
        "name": "Pima Indians Diabetes",
        "file": settings.data.dataset_file,
        "n_rows": int(len(cleaned)),
        "n_features": len(settings.data.feature_names),
        "class_balance": {
            settings.data.negative_label: int((target == 0).sum()),
            settings.data.positive_label: int((target == 1).sum()),
        },
        "positive_rate": float(target.mean()),
        "cleaning": report.to_dict(),
        "features": [
            {
                "feature": name,
                **spec.model_dump(),
                "zero_as_missing": name in settings.data.zero_as_missing,
                "n_missing": report.missing_after[name],
            }
            for name, spec in settings.data.features.items()
        ],
        "disclaimer": settings.project.disclaimer,
    }


def _model_view(key: str, r: dict, selected: str) -> dict:
    return {
        "model_id": r["model_id"],
        "algorithm": key,
        "name": r["name"],
        "explainer": "TreeExplainer" if ALGORITHMS[key].explainer == "tree" else "KernelExplainer",
        "rationale": ALGORITHMS[key].rationale,
        "params": r["params"],
        "threshold": r["threshold"],
        "is_selected": key == selected,
        "cv": r["cv"],
        "cv_at_0_5": r["cv_at_0_5"],
        "test": r["test"],
        "test_ci95": r["test_ci95"],
        "test_reliability": r["test_reliability"],
        "fit_seconds": r["fit_seconds"],
    }


def list_models(settings: Settings) -> dict:
    summary = load_summary(settings)
    selected = summary["selected_model"]
    return {
        "trained_at": summary["trained_at"],
        "selected_model": selected,
        "selection_reason": summary["selection_reason"],
        "selection_rule": summary["config"]["selection"],
        "cv_protocol": summary["config"]["experiment"],
        "dataset": {k: v for k, v in summary["dataset"].items() if k != "cleaning"},
        "notes": summary["notes"],
        "models": [_model_view(k, r, selected) for k, r in summary["models"].items()],
        "disclaimer": settings.project.disclaimer,
    }


def selected_model(settings: Settings) -> dict:
    summary = load_summary(settings)
    key = summary["selected_model"]
    return {
        **_model_view(key, summary["models"][key], key),
        "selection_reason": summary["selection_reason"],
        "disclaimer": settings.project.disclaimer,
    }
