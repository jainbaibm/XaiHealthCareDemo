# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\api\predictions.py
"""Patient prediction with explanation, history, stored and global explanations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from app.api.auth import current_user
from app.api.deps import get_repository, settings_dep
from app.core.config import Settings
from app.schemas import Algorithm, HistoryResponse, PredictionRequest, PredictionResponse
from app.services import prediction_service
from app.storage.base import BaseRepository
from app.xai.shap_explainer import load_global

router = APIRouter(tags=["predictions"], dependencies=[Depends(current_user)])


@router.post(
    "/predictions",
    status_code=status.HTTP_201_CREATED,
    response_model=PredictionResponse,
    summary="Predict for one (synthetic) patient, explain with SHAP and save to the workbook",
)
def create_prediction(
    body: PredictionRequest,
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    user: dict = Depends(current_user),
) -> dict:
    return prediction_service.predict_and_explain(
        settings, repo, body.features.model_dump(), body.algorithm, body.synthetic_patient_id, user["user_id"]
    )


@router.get("/predictions", response_model=HistoryResponse, summary="Prediction history, newest first")
def list_predictions(
    limit: int = Query(50, ge=1, le=500),
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
) -> dict:
    return prediction_service.history(settings, repo, limit)


@router.get("/explanations/global", summary="Global SHAP (beeswarm, mean |SHAP|, dependence) + permutation importance")
def global_explanation(
    algorithm: Algorithm | None = None,
    include_points: bool = Query(True, description="Include per-patient beeswarm points (about 1,200 values)."),
    settings: Settings = Depends(settings_dep),
) -> dict:
    result = dict(load_global(algorithm, settings))
    if not include_points:
        result.pop("beeswarm", None)
    result["disclaimer"] = settings.project.disclaimer
    result["note"] = (
        "SHAP values describe how the model uses each feature on the test set. They are associations "
        "learned by the model, not causes."
    )
    return result


@router.get("/explanations/{explanation_id}", summary="A stored explanation with its prediction")
def get_explanation(
    explanation_id: str,
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
) -> dict:
    return prediction_service.get_explanation(settings, repo, explanation_id)
