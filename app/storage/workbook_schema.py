# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\storage\workbook_schema.py
"""Workbook schema: one sheet per entity, a fixed header row, a text primary key.

Long formats (``explanation_values``, ``model_evaluations``) keep the workbook readable and
filterable in Excel and let new features or metrics be added without schema changes.
Column names here are the single source of truth for Python, the workbook and the JSON API.
"""

from __future__ import annotations

from dataclasses import dataclass

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


@dataclass(frozen=True)
class SheetSpec:
    name: str
    key: str
    columns: list[str]
    text_columns: tuple[str, ...] = ()  # stored as text so Excel never reformats them (IDs)


def _sheet(name: str, key: str, columns: list[str], extra_text: tuple[str, ...] = ()) -> SheetSpec:
    ids = tuple(c for c in columns if c.endswith("_id"))
    return SheetSpec(name, key, columns, ids + extra_text)


SHEETS: dict[str, SheetSpec] = {
    s.name: s
    for s in [
        _sheet("users", "user_id", ["user_id", "username", "password_hash", "role", "created_at"]),
        _sheet(
            "datasets",
            "dataset_id",
            ["dataset_id", "name", "file", "source_url", "sha256", "n_rows", "n_positive", "created_at"],
            ("sha256",),
        ),
        _sheet(
            "dataset_metadata",
            "metadata_id",
            [
                "metadata_id",
                "dataset_id",
                "feature",
                "unit",
                "description",
                "min_valid",
                "max_valid",
                "zero_as_missing",
                "n_missing",
            ],
        ),
        _sheet(
            "models",
            "model_id",
            [
                "model_id",
                "dataset_id",
                "algorithm",
                "name",
                "params_json",
                "threshold",
                "threshold_eligible",
                "is_selected",
                "selection_reason",
                "file_path",
                "trained_at",
                "created_at",
            ],
        ),
        _sheet(
            "model_evaluations",
            "evaluation_id",
            ["evaluation_id", "model_id", "split", "metric", "value", "sd", "ci_low", "ci_high", "threshold"],
        ),
        _sheet("patient_inputs", "input_id", ["input_id", "synthetic_patient_id", *FEATURES, "created_at"]),
        _sheet(
            "predictions",
            "prediction_id",
            [
                "prediction_id",
                "input_id",
                "model_id",
                "user_id",
                "probability",
                "predicted_class",
                "predicted_label",
                "threshold",
                "created_at",
            ],
        ),
        _sheet(
            "explanations",
            "explanation_id",
            [
                "explanation_id",
                "prediction_id",
                "method",
                "explainer",
                "output_space",
                "base_value",
                "model_output",
                "additivity_gap",
                "summary_text",
                "seconds",
                "created_at",
            ],
        ),
        _sheet(
            "explanation_values",
            "value_id",
            ["value_id", "explanation_id", "feature", "feature_value", "imputed", "attribution", "rank"],
        ),
        _sheet(
            "experiments",
            "experiment_id",
            [
                "experiment_id",
                "model_id",
                "rq",
                "status",
                "metric",
                "value",
                "details_json",
                "result_path",
                "started_at",
                "finished_at",
            ],
        ),
    ]
}
