# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\api\deps.py
"""Shared dependencies: settings, the single repository instance and the job manager."""

from __future__ import annotations

from functools import lru_cache

from app.core.config import Settings, get_settings
from app.services.jobs import JobManager
from app.storage.base import BaseRepository
from app.storage.excel_repository import ExcelRepository


@lru_cache
def get_repository() -> BaseRepository:
    settings = get_settings()
    return ExcelRepository(
        settings.paths.workbook,
        backup_dir=settings.paths.data_dir / "backups",
        disclaimer=settings.project.disclaimer,
    )


@lru_cache
def get_jobs() -> JobManager:
    return JobManager()


def settings_dep() -> Settings:
    return get_settings()
