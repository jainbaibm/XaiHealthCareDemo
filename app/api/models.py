# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\api\models.py
"""Training (background job), job status and model comparison."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, status

from app.api.auth import current_user, require_researcher
from app.api.deps import get_jobs, get_repository, settings_dep
from app.core.config import Settings
from app.core.errors import NotFoundError
from app.schemas import JobResponse, TrainRequest
from app.services import model_service, training_service
from app.services.jobs import JobManager
from app.storage.base import BaseRepository

router = APIRouter(tags=["models"], dependencies=[Depends(current_user)])


@router.post(
    "/models/train",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobResponse,
    summary="Start training in the background; poll /api/jobs/{job_id}",
)
def train(
    background: BackgroundTasks,
    body: TrainRequest | None = None,
    settings: Settings = Depends(settings_dep),
    repo: BaseRepository = Depends(get_repository),
    jobs: JobManager = Depends(get_jobs),
    _: dict = Depends(require_researcher),
) -> dict:
    body = body or TrainRequest()
    job = jobs.create("train")
    background.add_task(
        jobs.run,
        job["job_id"],
        lambda: training_service.run_training(settings, repo, body.algorithms, body.compute_global),
    )
    return job


@router.get("/jobs/{job_id}", response_model=JobResponse, summary="Status of a background job")
def job_status(job_id: str, jobs: JobManager = Depends(get_jobs)) -> dict:
    job = jobs.get(job_id)
    if not job:
        raise NotFoundError(f"Job {job_id} not found (jobs are kept in memory until the server restarts).")
    return job


@router.get("/models", summary="All trained models with CV (mean +/- SD) and test metrics")
def list_models(settings: Settings = Depends(settings_dep)) -> dict:
    return model_service.list_models(settings)


@router.get("/models/selected", summary="The selected model and why it was selected")
def selected(settings: Settings = Depends(settings_dep)) -> dict:
    return model_service.selected_model(settings)
