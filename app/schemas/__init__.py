# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\schemas\__init__.py
"""Pydantic v2 request and response models (the JSON contract of the API).

``PatientFeatures`` is generated from ``config.yaml`` so the server-side ranges, the Swagger
documentation and the browser form all come from one definition.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from app.core.config import get_settings

Algorithm = Literal["logistic_regression", "decision_tree", "random_forest", "svm"]


def _patient_model() -> type[BaseModel]:
    settings = get_settings()
    fields: dict[str, Any] = {}
    for name, spec in settings.data.features.items():
        fields[name] = (
            Annotated[
                float | None,
                Field(
                    default=None,
                    ge=spec.min,
                    le=spec.max,
                    description=f"{spec.description} ({spec.unit}, {spec.min:g}-{spec.max:g}). Null = not measured.",
                ),
            ],
            None,
        )
    return create_model("PatientFeatures", __config__=ConfigDict(extra="forbid", title="PatientFeatures"), **fields)


PatientFeatures = _patient_model()


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "synthetic_patient_id": "P-0001",
                "features": {
                    "Pregnancies": 6,
                    "Glucose": 148,
                    "BloodPressure": 72,
                    "SkinThickness": 35,
                    "Insulin": None,
                    "BMI": 33.6,
                    "DiabetesPedigreeFunction": 0.627,
                    "Age": 50,
                },
                "algorithm": None,
            }
        },
    )
    synthetic_patient_id: str | None = Field(
        None,
        pattern=r"^[A-Za-z0-9_-]{1,32}$",
        description="Synthetic identifier only (no names or real IDs). Generated if omitted.",
    )
    features: PatientFeatures  # type: ignore[valid-type]
    algorithm: Algorithm | None = Field(None, description="Model to use; null = the selected model.")


class Contribution(BaseModel):
    feature: str
    value: float
    unit: str
    imputed: bool
    attribution: float
    rank: int


class LogOddsView(BaseModel):
    output_space: Literal["log-odds"]
    explainer: str
    base_value: float
    model_output: float
    additivity_gap: float
    attributions: dict[str, float]


class Summary(BaseModel):
    what: str
    why: str
    how_to_read: str
    limitations: str
    text: str


class Explanation(BaseModel):
    explanation_id: str | None = None
    method: str
    explainer: str
    output_space: str
    base_value: float
    model_output: float
    additivity_gap: float
    contributions: list[Contribution]
    log_odds: LogOddsView | None = None
    summary: Summary | None = None
    seconds: float | None = None


class ModelRef(BaseModel):
    model_id: str
    algorithm: str
    name: str
    threshold: float


class PredictionResponse(BaseModel):
    prediction_id: str
    synthetic_patient_id: str
    created_at: str
    model: ModelRef
    probability: float
    predicted_class: int
    predicted_label: str
    explanation: Explanation | None
    warnings: list[str]
    saved: bool
    disclaimer: str


class HistoryItem(BaseModel):
    prediction_id: str
    synthetic_patient_id: str | None
    created_at: str
    algorithm: str | None
    probability: float
    threshold: float
    predicted_class: int
    predicted_label: str
    explanation_id: str | None
    top_feature: str | None


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    disclaimer: str


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithms: list[Algorithm] | None = Field(None, description="Subset to train; null = all four.")
    compute_global: bool = Field(True, description="Pre-compute global SHAP (SVM takes about a minute).")


class JobResponse(BaseModel):
    job_id: str
    kind: str
    status: Literal["queued", "running", "done", "failed"]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
