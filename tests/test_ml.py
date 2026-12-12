# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_ml.py
"""Pipeline leakage, metrics, threshold choice, model selection and training outputs."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.ml.data import load_split
from app.ml.evaluate import choose_threshold, metrics_at_threshold, select_model
from app.ml.pipeline import ALGORITHMS, build_pipeline
from app.ml.predict import POSITIVE_LABEL, predict


def test_imputer_learns_from_training_data_only(settings):
    split = load_split(settings)
    pipeline = build_pipeline("logistic_regression", settings).fit(split.X_train, split.y_train)
    learned = pipeline.named_steps["imputer"].statistics_
    np.testing.assert_allclose(learned, split.X_train.median().to_numpy())
    assert not np.allclose(learned, split.X_test.median().to_numpy())


def test_tree_pipelines_have_no_scaler():
    for key, algorithm in ALGORITHMS.items():
        steps = [name for name, _ in build_pipeline(key).steps]
        assert ("scaler" in steps) == algorithm.scaled


def test_metrics_match_hand_calculation():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.2, 0.7, 0.1, 0.1, 0.3, 0.2])
    m = metrics_at_threshold(y, p, 0.5)
    assert m["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 1, "tp": 2}
    assert m["recall"] == pytest.approx(2 / 3) and m["fnr"] == pytest.approx(1 / 3)
    assert m["precision"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(4 / 5)


def test_threshold_choice_is_recall_first_with_precision_floor():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.35).astype(int)  # imbalanced like Pima, so the precision floor binds
    p = np.clip(y * 0.35 + rng.normal(0.35, 0.15, 2000), 0, 1)
    choice = choose_threshold(y, p, min_recall=0.8, min_precision=0.5)
    assert choice.eligible and choice.recall >= 0.8 and choice.precision >= 0.5
    for t in np.round(np.arange(0.05, 0.951, 0.01), 2):
        pred = p >= t
        recall, precision = (pred & (y == 1)).sum() / y.sum(), (pred & (y == 1)).sum() / max(pred.sum(), 1)
        if recall > choice.recall:
            assert precision < 0.5, f"threshold {t} has higher recall and meets the floor, so it should be chosen"
    impossible = choose_threshold(y, p, min_recall=0.99, min_precision=0.99)
    assert not impossible.eligible


def _candidate(recall, eligible, pr_auc, brier=0.2):
    return {
        "threshold": {"recall": recall, "eligible": eligible, "threshold": 0.3, "precision": 0.5},
        "cv": {"pr_auc": {"mean": pr_auc}, "brier": {"mean": brier}},
    }


def test_model_selection_rules():
    key, _ = select_model({"a": _candidate(0.90, True, 0.6), "b": _candidate(0.95, False, 0.9)}, 0.01)
    assert key == "a", "ineligible models are never selected while an eligible one exists"
    key, reason = select_model({"a": _candidate(0.900, True, 0.6), "b": _candidate(0.895, True, 0.7)}, 0.01)
    assert key == "b" and "tie" in reason, "recall ties are broken by PR-AUC"
    key, reason = select_model({"a": _candidate(0.7, False, 0.6), "b": _candidate(0.6, False, 0.7)}, 0.01)
    assert key == "b" and "No model met" in reason


def test_training_outputs(trained):
    settings, summary = trained
    assert set(summary["models"]) == set(ALGORITHMS)
    assert summary["selected_model"] in ALGORITHMS and summary["selection_reason"]
    for key, result in summary["models"].items():
        assert (settings.paths.models_dir / f"{key}.joblib").exists()
        assert 0.5 < result["test"]["roc_auc"] <= 1
        assert result["cv"]["recall"]["sd"] >= 0
        assert result["threshold"]["threshold"] in np.round(np.arange(0.05, 0.951, 0.01), 2)
    saved = json.loads((settings.paths.models_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert saved["selected_model"] == summary["selected_model"]


def test_prediction_uses_saved_threshold(trained, patient):
    settings, summary = trained
    result = predict(patient, settings=settings)
    assert result["algorithm"] == summary["selected_model"]
    assert result["predicted_class"] == int(result["probability"] >= result["threshold"])
    assert result["predicted_label"] == POSITIVE_LABEL or result["predicted_class"] == 0
    assert "not a diagnostic tool" in result["disclaimer"]
