# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\api\research.py
"""Explanation-quality experiments, dataset upload/EDA, LIME comparison and reports."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, UploadFile, status
from fastapi.responses import HTMLResponse, Response

from app.api.auth import current_user, require_researcher
from app.api.deps import get_jobs, get_repository, settings_dep
from app.core.config import Settings
from app.schemas import JobResponse
from app.services import dataset_service, experiment_service, prediction_service, report_service
from app.services.jobs import JobManager
from app.storage.base import BaseRepository

router = APIRouter(tags=["research"])
RQ = Literal["rq1", "rq2", "rq3"]


@router.get("/experiments", summary="Which experiments have results")
def experiments_status(settings: Settings = Depends(settings_dep), _: dict = Depends(current_user)) -> dict:
    return experiment_service.status(settings)


@router.get(
    "/experiments/{rq}", summary="Results of one research question (RQ1 agreement, RQ2 stability, RQ3 faithfulness)"
)
def experiment_result(rq: RQ, settings: Settings = Depends(settings_dep), _: dict = Depends(current_user)) -> dict:
    return experiment_service.get(settings, rq)


@router.post(
    "/experiments/{rq}/run",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    summary="Run one experiment, or 'all', in the background (several minutes)",
)
def run_experiment(
    rq: Literal["rq1", "rq2", "rq3", "all"],
    background: BackgroundTasks,
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    jobs: JobManager = Depends(get_jobs),
    _: dict = Depends(require_researcher),
) -> dict:
    rqs = ["rq1", "rq2", "rq3"] if rq == "all" else [rq]
    job = jobs.create("experiments")
    background.add_task(jobs.run, job["job_id"], lambda: experiment_service.run_and_record(settings, repo, rqs))
    return job


@router.get("/datasets", summary="Registered datasets (public dataset and uploads)")
def datasets(
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    _: dict = Depends(current_user),
) -> dict:
    return dataset_service.list_datasets(settings, repo)


@router.post(
    "/datasets/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload a CSV with the 8 features and Outcome (validated; other columns are dropped)",
)
async def upload(
    file: UploadFile = File(...),
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    _: dict = Depends(require_researcher),
) -> dict:
    content = await file.read(dataset_service.MAX_BYTES + 1)
    return dataset_service.upload_csv(settings, repo, file.filename or "upload.csv", content)


@router.get("/dataset/eda", summary="Exploratory data analysis: distributions by outcome, missing values, correlations")
def eda(
    dataset_id: str | None = None,
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    _: dict = Depends(current_user),
) -> dict:
    return dataset_service.eda(settings, repo, dataset_id)


@router.post("/predictions/{prediction_id}/lime", summary="Explain a stored prediction with LIME and compare with SHAP")
def lime(
    prediction_id: str,
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    _: dict = Depends(current_user),
) -> dict:
    return prediction_service.lime_for_prediction(settings, repo, prediction_id)


@router.get(
    "/reports/{prediction_id}",
    summary="Report for one prediction as HTML or PDF",
    response_class=Response,
    responses={200: {"content": {"text/html": {}, "application/pdf": {}}}},
)
def report(
    prediction_id: str,
    format: Literal["html", "pdf"] = Query("html"),
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    _: dict = Depends(current_user),
):
    data = prediction_service.report_data(settings, repo, prediction_id)
    name = f"xai_report_{data['patient_id']}_{prediction_id[:8]}"
    if format == "pdf":
        return Response(
            report_service.render_pdf(data, settings),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'},
        )
    return HTMLResponse(report_service.render_html(data, settings))
