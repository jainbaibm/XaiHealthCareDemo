# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_api.py
"""End-to-end API tests with FastAPI's TestClient on an isolated workspace and workbook."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.auth import current_user
from app.api.deps import get_jobs, get_repository, settings_dep
from app.main import app
from app.services.jobs import JobManager
from app.services.training_service import register_training
from app.storage.excel_repository import ExcelRepository
from tests.conftest import make_settings

RESEARCHER = {"user_id": "u-test", "username": "researcher", "role": "researcher"}


def _client(settings) -> tuple[TestClient, ExcelRepository]:
    repo = ExcelRepository(settings.paths.workbook, disclaimer=settings.project.disclaimer)
    repo.initialise()
    app.dependency_overrides[settings_dep] = lambda: settings
    app.dependency_overrides[get_repository] = lambda: repo
    jobs = JobManager()
    app.dependency_overrides[get_jobs] = lambda: jobs
    app.dependency_overrides[current_user] = lambda: RESEARCHER
    return TestClient(app), repo  # not used as a context manager: start-up would touch the real workbook


@pytest.fixture()
def api(trained):
    settings, summary = trained
    client, repo = _client(settings)
    register_training(summary, settings, repo)
    yield client, repo, settings
    app.dependency_overrides.clear()


def test_health_and_models(api):
    client, _, settings = api
    health = client.get("/api/health").json()
    assert health["models"]["trained"] and health["workbook"]["rows"]["models"] == 4
    assert health["disclaimer"] == settings.project.disclaimer
    models = client.get("/api/models").json()
    assert len(models["models"]) == 4 and sum(m["is_selected"] for m in models["models"]) == 1
    assert client.get("/api/models/selected").json()["algorithm"] == models["selected_model"]
    assert client.get("/api/dataset/summary").json()["n_rows"] == 768


def test_prediction_is_explained_saved_and_listed(api, patient):
    client, repo, _ = api
    response = client.post("/api/predictions", json={"synthetic_patient_id": "P-1", "features": patient})
    assert response.status_code == 201
    body = response.json()
    assert body["saved"] and "not a diagnostic tool" in body["disclaimer"]
    explanation = body["explanation"]
    total = explanation["base_value"] + sum(c["attribution"] for c in explanation["contributions"])
    assert total == pytest.approx(body["probability"], abs=5e-3)
    assert repo.get("predictions", body["prediction_id"])["probability"] == pytest.approx(body["probability"])
    assert len(repo.list("explanation_values", {"explanation_id": explanation["explanation_id"]})) == 8
    stored = client.get(f"/api/explanations/{explanation['explanation_id']}").json()
    assert stored["synthetic_patient_id"] == "P-1" and stored["contributions"][0]["rank"] == 1
    history = client.get("/api/predictions").json()
    assert history["items"][0]["prediction_id"] == body["prediction_id"]


def test_invalid_input_gives_field_messages(api, patient):
    client, repo, _ = api
    before = len(repo.list("predictions"))
    bad = {**patient, "Glucose": 1000, "Height": 170}
    response = client.post("/api/predictions", json={"features": bad})
    assert response.status_code == 422
    fields = {d["field"] for d in response.json()["error"]["details"]}
    assert fields == {"features.Glucose", "features.Height"}
    assert (
        client.post("/api/predictions", json={"synthetic_patient_id": "Ann Smith", "features": patient}).status_code
        == 422
    )
    assert len(repo.list("predictions")) == before, "rejected inputs must not be saved"


def test_locked_workbook_still_returns_prediction(api, patient):
    client, repo, _ = api
    repo.owner_file.write_text("lock")
    try:
        body = client.post("/api/predictions", json={"features": patient}).json()
    finally:
        repo.owner_file.unlink()
    assert body["saved"] is False and any("Close xai_store.xlsx" in w for w in body["warnings"])
    assert body["explanation"] is not None


def test_errors_use_one_shape(api):
    client, _, _ = api
    for path in ("/api/explanations/missing", "/api/jobs/missing"):
        response = client.get(path)
        assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"
        assert "disclaimer" in response.json()


def test_untrained_returns_409_and_training_job_runs(tmp_path, patient):
    settings = make_settings(tmp_path)
    client, repo = _client(settings)
    try:
        response = client.post("/api/predictions", json={"features": patient})
        assert response.status_code == 409 and response.json()["error"]["code"] == "model_not_trained"
        job = client.post("/api/models/train", json={"algorithms": ["decision_tree"], "compute_global": False})
        assert job.status_code == 202
        status = client.get(f"/api/jobs/{job.json()['job_id']}").json()  # TestClient runs background tasks inline
        assert status["status"] == "done", status
        assert status["result"]["selected_model"] == "decision_tree"
        assert repo.list("models", {"is_selected": True})[0]["algorithm"] == "decision_tree"
        assert client.post("/api/predictions", json={"features": patient}).status_code == 201
    finally:
        app.dependency_overrides.clear()


def test_frontend_is_served_offline_with_disclaimer():
    client = TestClient(app)
    page = client.get("/")
    assert page.status_code == 200 and "Research demonstration only." in page.text
    assert "cdn" not in page.text.lower() and "https://" not in page.text, (
        "every asset must be local for the offline demo"
    )
    for asset in ("/vendor/bootstrap.min.css", "/vendor/chart.umd.js", "/js/app.js", "/js/charts.js", "/css/app.css"):
        assert client.get(asset).status_code == 200, asset
    assert client.get("/docs").status_code == 200, "the static mount must not hide the API docs"
