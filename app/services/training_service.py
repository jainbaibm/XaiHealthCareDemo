# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\training_service.py
"""Training use case: run app.ml.train and record datasets, models and evaluations in the workbook."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.core.config import Settings
from app.ml.predict import ModelNotTrainedError, load_summary
from app.ml.train import train_all
from app.services.jobs import utc_now
from app.storage.base import BaseRepository, Row, new_id

logger = logging.getLogger(__name__)


def _dataset_row(summary: dict, settings: Settings, repo: BaseRepository) -> tuple[str, list[Row], list[Row]]:
    """Return (dataset_id, new dataset rows, new metadata rows); reuses an existing dataset by checksum."""
    manifest_path = settings.paths.data_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    sha = manifest.get("sha256", "")
    existing = repo.list("datasets", {"sha256": sha}, limit=1) if sha else []
    if existing:
        return existing[0]["dataset_id"], [], []
    dataset_id = new_id()
    data = summary["dataset"]
    n_rows = data["n_train"] + data["n_test"]
    dataset = {
        "dataset_id": dataset_id,
        "name": "Pima Indians Diabetes",
        "file": data["file"],
        "source_url": manifest.get("source", settings.data.source_url),
        "sha256": sha,
        "n_rows": n_rows,
        "n_positive": round(
            data["train_positive_rate"] * data["n_train"] + data["test_positive_rate"] * data["n_test"]
        ),
        "created_at": utc_now(),
    }
    missing = data["cleaning"]["missing_after"]
    metadata = [
        {
            "metadata_id": new_id(),
            "dataset_id": dataset_id,
            "feature": name,
            "unit": spec.unit,
            "description": spec.description,
            "min_valid": spec.min,
            "max_valid": spec.max,
            "zero_as_missing": name in settings.data.zero_as_missing,
            "n_missing": missing.get(name, 0),
        }
        for name, spec in settings.data.features.items()
    ]
    return dataset_id, [dataset], metadata


def register_training(summary: dict, settings: Settings, repo: BaseRepository) -> int:
    """Record a training summary in the workbook (idempotent). Returns the number of models added."""
    known = {row["model_id"] for row in repo.list("models")}
    new_models = {k: r for k, r in summary["models"].items() if r["model_id"] not in known}
    if not new_models:
        return 0
    dataset_id, datasets, metadata = _dataset_row(summary, settings, repo)
    now = utc_now()
    models, evaluations = [], []
    for key, r in new_models.items():
        selected = key == summary["selected_model"]
        models.append(
            {
                "model_id": r["model_id"],
                "dataset_id": dataset_id,
                "algorithm": key,
                "name": r["name"],
                "params_json": json.dumps(r["params"]),
                "threshold": r["threshold"]["threshold"],
                "threshold_eligible": r["threshold"]["eligible"],
                "is_selected": selected,
                "selection_reason": summary["selection_reason"] if selected else r["threshold"]["reason"],
                "file_path": f"models/{r['file']}",
                "trained_at": summary["trained_at"],
                "created_at": now,
            }
        )
        for metric, stats in r["cv"].items():
            evaluations.append(
                {
                    "evaluation_id": new_id(),
                    "model_id": r["model_id"],
                    "split": "cv",
                    "metric": metric,
                    "value": stats["mean"],
                    "sd": stats["sd"],
                    "threshold": r["threshold"]["threshold"],
                }
            )
        for metric, value in r["test"].items():
            if metric == "confusion_matrix":
                continue
            ci = r["test_ci95"].get(metric, [None, None])
            evaluations.append(
                {
                    "evaluation_id": new_id(),
                    "model_id": r["model_id"],
                    "split": "test",
                    "metric": metric,
                    "value": value,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "threshold": r["threshold"]["threshold"],
                }
            )
    previously_selected = {
        row["model_id"]: {"is_selected": False} for row in repo.list("models", {"is_selected": True})
    }
    repo.write(
        add={"datasets": datasets, "dataset_metadata": metadata, "models": models, "model_evaluations": evaluations},
        update={"models": previously_selected} if previously_selected else None,
    )
    logger.info("Registered %d models in the workbook", len(models))
    return len(models)


def sync_from_disk(settings: Settings, repo: BaseRepository) -> int:
    """At start-up: record models trained with the CLI that the workbook does not know yet."""
    try:
        summary = load_summary(settings)
    except ModelNotTrainedError:
        return 0
    return register_training(summary, settings, repo)


def run_training(
    settings: Settings, repo: BaseRepository, algorithms: list[str] | None, compute_global: bool
) -> dict[str, Any]:
    summary = train_all(algorithms, settings=settings, compute_global=compute_global)
    added = register_training(summary, settings, repo)
    return {
        "selected_model": summary["selected_model"],
        "selection_reason": summary["selection_reason"],
        "models_registered": added,
        "models": {
            k: {
                "threshold": r["threshold"]["threshold"],
                "cv_recall": r["cv"]["recall"]["mean"],
                "test_recall": r["test"]["recall"],
                "test_roc_auc": r["test"]["roc_auc"],
            }
            for k, r in summary["models"].items()
        },
    }
