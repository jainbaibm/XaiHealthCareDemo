# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\main.py
"""FastAPI application (modular monolith). Run:  uvicorn app.main:app --reload

Start-up: create folders, create or upgrade the Excel workbook, record models trained with
the CLI that the workbook does not know yet. The frontend (Step 4) is served from app/static.
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from app.api import auth, models, predictions, research, system
from app.api.deps import get_repository
from app.core.config import PROJECT_ROOT, get_settings
from app.core.errors import register_error_handlers
from app.core.logging import setup_logging
from app.services import experiment_service
from app.services.auth_service import ensure_default_users
from app.services.training_service import sync_from_disk
from app.storage.base import StorageError

logger = logging.getLogger(__name__)
STATIC_DIR = PROJECT_ROOT / "app" / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    setup_logging()
    repo = get_repository()
    try:
        repo.initialise()
        added = sync_from_disk(settings, repo)
        if added:
            logger.info("Recorded %d trained models in the workbook", added)
        experiment_service.sync_from_disk(settings, repo)
        ensure_default_users(settings, repo)
    except StorageError as exc:  # app still starts; predictions report "not saved"
        logger.error("Workbook not ready at start-up: %s", exc)
    yield


settings = get_settings()
app = FastAPI(
    title=settings.project.title,
    version="0.3.0",
    description=f"**{settings.project.disclaimer}**",
    lifespan=lifespan,
)
register_error_handlers(app)
if not settings.secret_key:
    logger.warning("XAI_SECRET_KEY is not set: using a random key, so sign-ins end when the server restarts.")
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.secret_key or secrets.token_hex(32),
    session_cookie="xai_session",
    max_age=8 * 3600,
    same_site="strict",
    https_only=False,  # the demo runs on http://localhost
)


@app.middleware("http")
async def revalidate_static(request: Request, call_next):
    """Browsers must re-check static files (cheap 304s on localhost), so an edited script is never stale."""
    response = await call_next(request)
    if not request.url.path.startswith("/api"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


for router in (auth.router, system.router, models.router, predictions.router, research.router):
    app.include_router(router, prefix="/api")

if (STATIC_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
else:

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")
