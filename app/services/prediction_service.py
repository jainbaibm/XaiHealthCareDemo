# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\prediction_service.py
"""Predict -> explain -> summarise -> save, and the prediction history.

If the workbook cannot be written (open in Excel), the user still gets the prediction and
explanation, with ``saved: false`` and a warning: the demo never fails on storage.
If the explanation fails, the prediction is still returned with ``explanation: null``.
"""

from __future__ import annotations

import logging
import random

import numpy as np

from app.core.config import Settings
from app.core.errors import AppError, NotFoundError
from app.ml.pipeline import ALGORITHMS
from app.ml.predict import predict
from app.services.jobs import utc_now
from app.storage.base import BaseRepository, Row, StorageError, WorkbookLockedError, new_id
from app.xai.shap_explainer import ExplanationError, explain_local
from app.xai.summary import build_summary

logger = logging.getLogger(__name__)


def _explanation_rows(
    explanation: dict,
    prediction_id: str,
    now: str,
    method: str | None = None,
    values: list[tuple[str, float, bool, float, int]] | None = None,
    summary_text: str = "",
) -> tuple[Row, list[Row]]:
    explanation_id = new_id()
    header = {
        "explanation_id": explanation_id,
        "prediction_id": prediction_id,
        "method": method or explanation["method"],
        "explainer": explanation["explainer"],
        "output_space": explanation["output_space"],
        "base_value": explanation["base_value"],
        "model_output": explanation["model_output"],
        "additivity_gap": explanation["additivity_gap"],
        "summary_text": summary_text,
        "seconds": explanation.get("seconds"),
        "created_at": now,
    }
    rows = [
        {
            "value_id": new_id(),
            "explanation_id": explanation_id,
            "feature": f,
            "feature_value": v,
            "imputed": imp,
            "attribution": a,
            "rank": r,
        }
        for f, v, imp, a, r in (values or [])
    ]
    return header, rows


def predict_and_explain(
    settings: Settings,
    repo: BaseRepository,
    features: dict,
    algorithm: str | None,
    synthetic_patient_id: str | None,
    user_id: str = "",
) -> dict:
    prediction = predict(features, algorithm, settings)
    warnings = list(prediction["warnings"])
    explanation: dict | None = None
    try:
        explanation = explain_local(features, prediction["algorithm"], settings)
        explanation["summary"] = build_summary(prediction, explanation, settings)
    except ExplanationError as exc:
        logger.error("Explanation failed for model %s: %s", prediction["algorithm"], exc)
        warnings.append(f"The explanation could not be produced: {exc}")
        explanation = None

    now = utc_now()
    patient_id = synthetic_patient_id or f"P-{random.randint(0, 999_999):06d}"
    input_id, prediction_id = new_id(), new_id()
    adds: dict[str, list[Row]] = {
        "patient_inputs": [{"input_id": input_id, "synthetic_patient_id": patient_id, **features, "created_at": now}],
        "predictions": [
            {
                "prediction_id": prediction_id,
                "input_id": input_id,
                "model_id": prediction["model_id"],
                "user_id": user_id,
                "probability": prediction["probability"],
                "predicted_class": prediction["predicted_class"],
                "predicted_label": prediction["predicted_label"],
                "threshold": prediction["threshold"],
                "created_at": now,
            }
        ],
        "explanations": [],
        "explanation_values": [],
    }
    if explanation:
        values = [
            (c["feature"], c["value"], c["imputed"], c["attribution"], c["rank"]) for c in explanation["contributions"]
        ]
        header, rows = _explanation_rows(
            explanation, prediction_id, now, values=values, summary_text=explanation["summary"]["text"]
        )
        explanation["explanation_id"] = header["explanation_id"]
        adds["explanations"].append(header)
        adds["explanation_values"].extend(rows)
        if explanation.get("log_odds"):
            lo = explanation["log_odds"]
            ranked = sorted(lo["attributions"].items(), key=lambda kv: -abs(kv[1]))
            by_feature = {c["feature"]: c for c in explanation["contributions"]}
            lo_values = [
                (f, by_feature[f]["value"], by_feature[f]["imputed"], a, i + 1) for i, (f, a) in enumerate(ranked)
            ]
            lo_header, lo_rows = _explanation_rows(
                {**lo, "seconds": None}, prediction_id, now, method="shap_linear", values=lo_values
            )
            adds["explanations"].append(lo_header)
            adds["explanation_values"].extend(lo_rows)

    saved = True
    try:
        repo.write(add=adds)
    except WorkbookLockedError as exc:
        saved = False
        warnings.append(f"Not saved: {exc}")
    except StorageError as exc:
        saved = False
        logger.error("Saving prediction failed: %s", exc)
        warnings.append("Not saved: the workbook could not be written (see logs/app.log).")

    return {
        "prediction_id": prediction_id,
        "synthetic_patient_id": patient_id,
        "created_at": now,
        "model": {
            "model_id": prediction["model_id"],
            "algorithm": prediction["algorithm"],
            "name": prediction["model_name"],
            "threshold": prediction["threshold"],
        },
        "probability": prediction["probability"],
        "predicted_class": prediction["predicted_class"],
        "predicted_label": prediction["predicted_label"],
        "explanation": explanation,
        "warnings": warnings,
        "saved": saved,
        "disclaimer": settings.project.disclaimer,
    }


def history(settings: Settings, repo: BaseRepository, limit: int = 50) -> dict:
    predictions = repo.list("predictions", newest_first=True)
    inputs = {r["input_id"]: r for r in repo.list("patient_inputs")}
    models = {r["model_id"]: r for r in repo.list("models")}
    explanations: dict[str, Row] = {}
    for e in repo.list("explanations"):
        # History opens the probability-scale SHAP explanation; LIME comparisons and the
        # log-odds view are stored for the same prediction but are not the primary explanation.
        if e["method"] in ("shap_tree", "shap_kernel"):
            explanations[e["prediction_id"]] = e
    top: dict[str, str] = {
        v["explanation_id"]: v["feature"] for v in repo.list("explanation_values") if v.get("rank") == 1
    }
    items = []
    for p in predictions[:limit]:
        e = explanations.get(p["prediction_id"])
        items.append(
            {
                "prediction_id": p["prediction_id"],
                "synthetic_patient_id": inputs.get(p["input_id"], {}).get("synthetic_patient_id"),
                "created_at": p["created_at"],
                "algorithm": models.get(p["model_id"], {}).get("algorithm"),
                "probability": p["probability"],
                "threshold": p["threshold"],
                "predicted_class": p["predicted_class"],
                "predicted_label": p["predicted_label"],
                "explanation_id": e["explanation_id"] if e else None,
                "top_feature": top.get(e["explanation_id"]) if e else None,
            }
        )
    return {"items": items, "total": len(predictions), "disclaimer": settings.project.disclaimer}


def get_explanation(settings: Settings, repo: BaseRepository, explanation_id: str) -> dict:
    header = repo.get("explanations", explanation_id)
    if not header:
        raise NotFoundError(f"Explanation {explanation_id} not found")
    specs = settings.data.features
    values = sorted(repo.list("explanation_values", {"explanation_id": explanation_id}), key=lambda v: v["rank"])
    prediction = repo.get("predictions", header["prediction_id"]) or {}
    patient = repo.get("patient_inputs", prediction.get("input_id", "")) or {}
    model = repo.get("models", prediction.get("model_id", "")) or {}
    return {
        **header,
        "contributions": [
            {
                "feature": v["feature"],
                "value": v["feature_value"],
                "unit": specs[v["feature"]].unit,
                "imputed": bool(v["imputed"]),
                "attribution": v["attribution"],
                "rank": v["rank"],
            }
            for v in values
        ],
        "prediction": prediction,
        "synthetic_patient_id": patient.get("synthetic_patient_id"),
        "model": {"model_id": model.get("model_id"), "algorithm": model.get("algorithm"), "name": model.get("name")},
        "model_name": ALGORITHMS[model["algorithm"]].name if model.get("algorithm") in ALGORITHMS else None,
        "disclaimer": settings.project.disclaimer,
    }


# --------------------------------------------------------------------------- #
# LIME comparison for a stored prediction
# --------------------------------------------------------------------------- #
def _stored_case(settings: Settings, repo: BaseRepository, prediction_id: str) -> tuple[Row, Row, Row]:
    prediction = repo.get("predictions", prediction_id)
    if not prediction:
        raise NotFoundError(f"Prediction {prediction_id} not found")
    patient = repo.get("patient_inputs", prediction["input_id"]) or {}
    model = repo.get("models", prediction["model_id"]) or {}
    return prediction, patient, model


def _shap_header(repo: BaseRepository, prediction_id: str) -> Row | None:
    for e in repo.list("explanations", {"prediction_id": prediction_id}):
        if e["method"] in ("shap_tree", "shap_kernel"):
            return e
    return None


def lime_for_prediction(settings: Settings, repo: BaseRepository, prediction_id: str) -> dict:
    from app.ml.predict import load_bundle
    from app.xai.lime_explainer import explain_lime
    from app.xai.stats import rank_agreement

    prediction, patient, model = _stored_case(settings, repo, prediction_id)
    algorithm = model.get("algorithm")
    if not algorithm or load_bundle(algorithm, settings)["model_id"] != prediction["model_id"]:
        raise AppError(
            409,
            "model_changed",
            "The model behind this prediction has been retrained; LIME would explain a different model.",
        )
    features = {f: patient.get(f) for f in settings.data.feature_names}
    lime = explain_lime(features, algorithm, settings)
    shap_header = _shap_header(repo, prediction_id)
    agreement = None
    if shap_header:
        shap_rows = {
            v["feature"]: v["attribution"]
            for v in repo.list("explanation_values", {"explanation_id": shap_header["explanation_id"]})
        }
        lime_map = {c["feature"]: c["attribution"] for c in lime["contributions"]}
        names = settings.data.feature_names
        agreement = rank_agreement(
            np.array([shap_rows.get(f, 0.0) for f in names]), np.array([lime_map[f] for f in names]), settings.xai.top_k
        )
        agreement["top_k"] = settings.xai.top_k
    now = utc_now()
    values = [(c["feature"], c["value"], c["imputed"], c["attribution"], c["rank"]) for c in lime["contributions"]]
    header, rows = _explanation_rows(
        {**lime, "base_value": None, "additivity_gap": None},
        prediction_id,
        now,
        values=values,
        summary_text=f"LIME, {lime['num_samples']} samples, seed {lime['seed']}",
    )
    saved = True
    try:
        repo.write(add={"explanations": [header], "explanation_values": rows})
    except StorageError:
        saved = False
    lime["explanation_id"] = header["explanation_id"]
    return {
        "prediction_id": prediction_id,
        "lime": lime,
        "agreement": agreement,
        "saved": saved,
        "note": "LIME fits a simple local model around this patient from random samples; small differences from SHAP are expected.",
        "disclaimer": settings.project.disclaimer,
    }


def report_data(settings: Settings, repo: BaseRepository, prediction_id: str) -> dict:
    """Everything a report needs, read from the workbook."""
    prediction, patient, model = _stored_case(settings, repo, prediction_id)
    header = _shap_header(repo, prediction_id)
    if not header:
        raise NotFoundError("This prediction has no stored SHAP explanation.")
    explanation = get_explanation(settings, repo, header["explanation_id"])
    lime_header = next(
        (
            e
            for e in repo.list("explanations", {"prediction_id": prediction_id}, newest_first=True)
            if e["method"] == "lime"
        ),
        None,
    )
    lime = get_explanation(settings, repo, lime_header["explanation_id"]) if lime_header else None
    specs = settings.data.features
    inputs = [
        {
            "feature": f,
            "unit": specs[f].unit,
            "description": specs[f].description,
            "value": patient.get(f),
            "used": next(c["value"] for c in explanation["contributions"] if c["feature"] == f),
        }
        for f in settings.data.feature_names
    ]
    paragraphs = (header.get("summary_text") or "").split("\n\n")
    return {
        "title": settings.project.title,
        "disclaimer": settings.project.disclaimer,
        "prediction": prediction,
        "patient_id": patient.get("synthetic_patient_id"),
        "model": {
            "algorithm": model.get("algorithm"),
            "name": ALGORITHMS[model["algorithm"]].name if model.get("algorithm") in ALGORITHMS else model.get("name"),
            "model_id": model.get("model_id"),
            "trained_at": model.get("trained_at"),
        },
        "inputs": inputs,
        "explanation": explanation,
        "lime": lime,
        "summary": paragraphs,
        "generated_at": utc_now(),
    }
