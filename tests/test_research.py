# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_research.py
"""LIME, statistics helpers, the RQ1-RQ3 experiments, upload/EDA, LIME comparison and reports."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from app.services import dataset_service, prediction_service, report_service
from app.services.training_service import register_training
from app.storage.excel_repository import ExcelRepository
from app.xai import experiments
from app.xai.lime_explainer import explain_lime, lime_values
from app.xai.stats import friedman_with_posthoc, holm, rank_agreement


def test_rank_agreement_and_holm():
    a = np.array([0.30, -0.20, 0.10, 0.0])
    same = rank_agreement(a, a * 2, k=2)
    assert same == {
        "spearman": pytest.approx(1.0),
        "kendall": pytest.approx(1.0),
        "jaccard_top_k": 1.0,
        "sign_top_k": 1.0,
    }
    flipped = rank_agreement(a, -a, k=2)
    assert flipped["spearman"] == pytest.approx(1.0) and flipped["sign_top_k"] == 0.0
    assert np.isnan(rank_agreement(a, np.zeros(4), k=2)["spearman"])
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_friedman_detects_a_clear_difference():
    rng = np.random.default_rng(0)
    groups = {"x": rng.normal(0, 1, 40), "y": rng.normal(0, 1, 40), "z": rng.normal(3, 1, 40)}
    result = friedman_with_posthoc(groups, alpha=0.05)
    assert result["p"] < 0.001
    significant = {p["pair"] for p in result["pairwise"] if p["significant"]}
    assert significant == {"x vs z", "y vs z"}


def test_lime_is_reproducible_with_a_seed(trained, patient):
    settings, _ = trained
    first = explain_lime(patient, "logistic_regression", settings)
    second = explain_lime(patient, "logistic_regression", settings)
    assert [c["attribution"] for c in first["contributions"]] == [c["attribution"] for c in second["contributions"]]
    assert first["contributions"][0]["feature"] == "Glucose"
    X = pd.DataFrame([patient])
    assert not np.allclose(
        lime_values(X, "logistic_regression", 1, settings), lime_values(X, "logistic_regression", 2, settings)
    )


def test_experiments_run_and_are_saved(trained):
    settings, _ = trained
    results = experiments.run(["rq1", "rq2", "rq3"], settings, algorithms=["logistic_regression", "decision_tree"])
    rq1, rq2, rq3 = results["rq1"], results["rq2"], results["rq3"]
    assert rq1["n_patients"] == 154 and -1 <= rq1["models"]["decision_tree"]["metrics"]["spearman"]["mean"] <= 1
    assert len(rq1["models"]["logistic_regression"]["per_patient"]["spearman"]) == 154
    assert rq2["models"]["logistic_regression"]["shap"]["lipschitz"]["n"] == 6
    for m in rq3["models"].values():
        assert m["auc"]["shap"]["mean"] > m["auc"]["random"]["mean"], "SHAP order should beat random deletion"
        assert 0 <= m["tests"]["shap_vs_random"]["p_holm"] <= 1
    assert experiments.load_result("rq3", settings)["rq"] == "rq3"
    assert {r["metric"] for r in experiments.summary_rows(rq3)} == {"auc_shap_mean", "auc_lime_mean", "auc_random_mean"}


def test_upload_keeps_only_expected_columns(settings):
    repo = ExcelRepository(settings.paths.workbook)
    df = pd.read_csv(settings.dataset_path).assign(Name="someone")
    result = dataset_service.upload_csv(settings, repo, "my data.csv", df.to_csv(index=False).encode())
    assert result["dropped_columns"] == ["Name"]
    stored = pd.read_csv(settings.paths.data_dir / "uploads" / f"{result['dataset']['dataset_id']}.csv")
    assert "Name" not in stored.columns and len(stored) == 768
    eda = dataset_service.eda(settings, repo, result["dataset"]["dataset_id"])
    glucose = next(f for f in eda["features"] if f["feature"] == "Glucose")
    assert glucose["missing"] == 5 and sum(glucose["counts"]["negative"]) + sum(glucose["counts"]["positive"]) == 763
    with pytest.raises(Exception) as err:
        dataset_service.upload_csv(settings, repo, "bad.csv", io.BytesIO(b"a,b\n1,2\n").getvalue())
    assert getattr(err.value, "status", None) == 422


def test_lime_comparison_and_reports(trained, patient):
    settings, summary = trained
    repo = ExcelRepository(settings.paths.workbook)
    register_training(summary, settings, repo)
    result = prediction_service.predict_and_explain(settings, repo, patient, "random_forest", "P-REPORT", "u1")
    comparison = prediction_service.lime_for_prediction(settings, repo, result["prediction_id"])
    assert comparison["saved"] and -1 <= comparison["agreement"]["spearman"] <= 1
    data = prediction_service.report_data(settings, repo, result["prediction_id"])
    assert data["lime"] is not None and data["inputs"][4]["value"] is None  # Insulin not entered
    page = report_service.render_html(data, settings)
    assert "not a diagnostic tool" in page and "P-REPORT" in page and "<svg" in page and "(imputed)" in page
    pdf = report_service.render_pdf(data, settings)
    assert pdf.startswith(b"%PDF") and len(pdf) > 2000


def test_history_links_the_shap_explanation_after_lime(trained, patient):
    """Regression: once LIME had run, History opened the LIME rows and showed them as SHAP."""
    settings, summary = trained
    repo = ExcelRepository(settings.paths.workbook)
    register_training(summary, settings, repo)
    result = prediction_service.predict_and_explain(settings, repo, patient, "svm", "P-HIST", "u1")
    prediction_service.lime_for_prediction(settings, repo, result["prediction_id"])
    item = next(
        i for i in prediction_service.history(settings, repo)["items"] if i["prediction_id"] == result["prediction_id"]
    )
    linked = prediction_service.get_explanation(settings, repo, item["explanation_id"])
    assert linked["method"] == "shap_kernel" and linked["base_value"] is not None
