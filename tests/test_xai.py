# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_xai.py
"""SHAP additivity, original units, log-odds view, global cache and plain-language summary."""

from __future__ import annotations

import json

import pytest

from app.ml.pipeline import ALGORITHMS
from app.ml.predict import load_bundle, predict
from app.xai.shap_explainer import compute_global, explain_local, load_global
from app.xai.summary import build_summary

EXACT = {"logistic_regression", "svm", "decision_tree"}


@pytest.mark.parametrize("algorithm", list(ALGORITHMS))
def test_local_shap_additivity_and_units(trained, patient, algorithm):
    settings, _ = trained
    result = explain_local(patient, algorithm, settings)
    assert result["output_space"] == "probability"
    reconstructed = result["base_value"] + sum(c["attribution"] for c in result["contributions"])
    assert reconstructed == pytest.approx(result["model_output"], abs=settings.xai.additivity_tolerance)
    if algorithm in EXACT:
        assert result["additivity_gap"] < 1e-6
    assert result["model_output"] == pytest.approx(predict(patient, algorithm, settings)["probability"])
    by_feature = {c["feature"]: c for c in result["contributions"]}
    assert by_feature["Glucose"]["value"] == 148 and by_feature["Glucose"]["unit"] == "mg/dL"
    insulin = by_feature["Insulin"]
    median = (
        load_bundle(algorithm, settings)["pipeline"]
        .named_steps["imputer"]
        .statistics_[settings.data.feature_names.index("Insulin")]
    )
    assert insulin["imputed"] and insulin["value"] == pytest.approx(median)
    assert [c["rank"] for c in result["contributions"]] == list(range(1, 9))


def test_logistic_regression_log_odds_view(trained, patient):
    settings, _ = trained
    log_odds = explain_local(patient, "logistic_regression", settings)["log_odds"]
    assert log_odds["output_space"] == "log-odds"
    assert log_odds["additivity_gap"] < 1e-6


def test_global_cache_is_written_and_refreshed(trained):
    settings, _ = trained
    result = compute_global("decision_tree", settings)
    assert len(result["mean_abs_shap"]) == 8 and len(result["permutation_importance"]) == 8
    assert len(result["beeswarm"]) == result["n_patients"] * 8
    assert result["max_additivity_gap"] < settings.xai.additivity_tolerance
    path = settings.paths.outputs_dir / "global" / "decision_tree.json"
    stale = json.loads(path.read_text(encoding="utf-8"))
    stale["model_id"] = "old-model"
    path.write_text(json.dumps(stale), encoding="utf-8")
    assert load_global("decision_tree", settings)["model_id"] == load_bundle("decision_tree", settings)["model_id"]


def test_summary_is_built_from_actual_values(trained, patient):
    settings, _ = trained
    prediction = predict(patient, "random_forest", settings)
    explanation = explain_local(patient, "random_forest", settings)
    summary = build_summary(prediction, explanation, settings)
    top = explanation["contributions"][0]
    assert top["feature"] in summary["why"]
    assert f"{prediction['probability']:.0%}" in summary["what"]
    assert "does not show that any feature causes" in summary["limitations"]
    assert "Insulin" in summary["limitations"], "imputed inputs must be disclosed"
