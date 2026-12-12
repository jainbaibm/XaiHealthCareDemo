# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\core\errors.py
"""One error shape for the whole API and the mapping from internal exceptions to HTTP codes.

Response body: {"error": {"code": "...", "message": "...", "details": [...]}, "disclaimer": "..."}
Request bodies are never logged, so patient values never reach the log file.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.ml.data import DataError
from app.ml.predict import ModelNotTrainedError
from app.storage.base import StorageError, UnknownSheetError, WorkbookCorruptError, WorkbookLockedError
from app.xai.shap_explainer import ExplanationError

logger = logging.getLogger(__name__)


class AppError(Exception):
    def __init__(self, status: int, code: str, message: str, details: list[Any] | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details or []


class NotFoundError(AppError):
    def __init__(self, message: str):
        super().__init__(404, "not_found", message)


def error_response(status: int, code: str, message: str, details: list[Any] | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {"code": code, "message": message, "details": details or []},
            "disclaimer": get_settings().project.disclaimer,
        },
    )


def _validation_details(exc: RequestValidationError) -> list[dict[str, str]]:
    """Readable per-field messages, using the units and ranges from config.yaml."""
    specs = get_settings().data.features
    details = []
    for err in exc.errors():
        loc = [str(p) for p in err["loc"] if p != "body"]
        field = ".".join(loc)
        name = loc[-1] if loc else ""
        if name in specs and err["type"] in ("greater_than_equal", "less_than_equal", "float_parsing", "float_type"):
            spec = specs[name]
            message = (
                f"Must be a number between {spec.min:g} and {spec.max:g} {spec.unit}; leave empty if not measured."
            )
        else:
            message = err["msg"]
        details.append({"field": field, "message": message})
    return details


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return error_response(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        return error_response(422, "validation_error", "Some inputs are invalid.", _validation_details(exc))

    @app.exception_handler(DataError)
    async def _data(_: Request, exc: DataError):
        details = [{"message": part.strip()} for part in str(exc).split(";") if part.strip()]
        return error_response(422, "invalid_data", "The data or inputs failed validation.", details)

    @app.exception_handler(ModelNotTrainedError)
    async def _not_trained(_: Request, exc: ModelNotTrainedError):
        return error_response(409, "model_not_trained", "No trained model yet. Train the models first.", [str(exc)])

    @app.exception_handler(WorkbookLockedError)
    async def _locked(_: Request, exc: WorkbookLockedError):
        return error_response(423, "workbook_locked", str(exc))

    @app.exception_handler(WorkbookCorruptError)
    async def _corrupt(_: Request, exc: WorkbookCorruptError):
        return error_response(500, "workbook_corrupt", str(exc))

    @app.exception_handler(UnknownSheetError)
    async def _unknown_sheet(_: Request, exc: UnknownSheetError):
        return error_response(404, "not_found", str(exc))

    @app.exception_handler(StorageError)
    async def _storage(_: Request, exc: StorageError):
        logger.error("Storage error: %s", exc)
        return error_response(500, "storage_error", str(exc))

    @app.exception_handler(ExplanationError)
    async def _explanation(_: Request, exc: ExplanationError):
        return error_response(500, "explanation_failed", str(exc))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return error_response(500, "internal_error", "Unexpected error; see logs/app.log.")
