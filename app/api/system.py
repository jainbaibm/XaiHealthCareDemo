# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\api\system.py
"""Health check, dataset summary and workbook download."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from app.api.auth import current_user, require_researcher
from app.api.deps import get_repository, settings_dep
from app.core.config import Settings
from app.core.errors import NotFoundError
from app.ml.predict import ModelNotTrainedError, load_summary
from app.services import model_service
from app.storage.base import BaseRepository, StorageError

router = APIRouter(tags=["system"])

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@router.get("/health", summary="Service status: models, workbook, versions")
def health(settings: Settings = Depends(settings_dep), repo: BaseRepository = Depends(get_repository)) -> dict:
    try:
        summary = load_summary(settings)
        models = {"trained": True, "selected_model": summary["selected_model"], "trained_at": summary["trained_at"]}
    except ModelNotTrainedError:
        models = {"trained": False, "selected_model": None, "trained_at": None}
    workbook = {"path": settings.paths.workbook.name, "exists": settings.paths.workbook.exists()}
    try:
        workbook["rows"] = repo.counts()  # type: ignore[attr-defined]
        workbook["readable"] = True
    except StorageError as exc:
        workbook.update(readable=False, error=str(exc))
    owner = settings.paths.workbook.with_name("~$" + settings.paths.workbook.name)
    workbook["open_in_excel"] = owner.exists()
    return {
        "status": "ok",
        "title": settings.project.title,
        "dataset_available": settings.dataset_path.exists(),
        "models": models,
        "workbook": workbook,
        "disclaimer": settings.project.disclaimer,
    }


@router.get("/dataset/summary", summary="Dataset size, class balance, units, valid ranges and missing values")
def dataset_summary(settings: Settings = Depends(settings_dep), _: dict = Depends(current_user)) -> dict:
    return model_service.dataset_summary(settings)


@router.get(
    "/workbook/download",
    summary="Download the Excel workbook (unencrypted; contains synthetic records only)",
    response_class=FileResponse,
    responses={200: {"content": {XLSX: {}}}},
)
def download_workbook(settings: Settings = Depends(settings_dep), _: dict = Depends(require_researcher)):
    path = settings.paths.workbook
    if not path.exists():
        raise NotFoundError("The workbook has not been created yet.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    return FileResponse(path, media_type=XLSX, filename=f"{path.stem}_{stamp}.xlsx")
