# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\api\auth.py
"""Login, logout and the current user (cookie session signed with XAI_SECRET_KEY)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api.deps import get_repository
from app.core.errors import AppError
from app.services import auth_service
from app.storage.base import BaseRepository

router = APIRouter(prefix="/auth", tags=["auth"])
logger = logging.getLogger(__name__)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def current_user(request: Request) -> dict:
    user = request.session.get("user")
    if not user:
        raise AppError(401, "not_authenticated", "Please sign in.")
    return user


def require_researcher(user: dict = Depends(current_user)) -> dict:
    if user["role"] != "researcher":
        raise AppError(403, "forbidden", "This action needs the Researcher role.")
    return user


@router.post("/login", summary="Sign in (sets a session cookie)")
def login(body: LoginRequest, request: Request, repo: BaseRepository = Depends(get_repository)) -> dict:
    user = auth_service.authenticate(repo, body.username, body.password)
    if not user:
        logger.info("Failed sign-in attempt")
        raise AppError(401, "invalid_credentials", "Wrong username or password.")
    request.session.clear()
    request.session["user"] = user
    return {"user": user}


@router.post("/logout", summary="Sign out")
def logout(request: Request) -> dict:
    request.session.clear()
    return {"ok": True}


@router.get("/me", summary="The signed-in user")
def me(user: dict = Depends(current_user)) -> dict:
    return {"user": user}
