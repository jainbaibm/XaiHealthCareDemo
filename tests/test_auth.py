# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_auth.py
"""Password hashing, first-run accounts, sign-in and role checks."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_repository, settings_dep
from app.core.security import hash_password, verify_password
from app.main import app
from app.services.auth_service import ensure_default_users
from app.storage.excel_repository import ExcelRepository


def test_password_hashing():
    stored = hash_password("correct horse", iterations=1000)
    assert stored.startswith("pbkdf2_sha256$1000$") and "correct horse" not in stored
    assert verify_password("correct horse", stored) and not verify_password("wrong", stored)
    assert hash_password("x", iterations=1000) != hash_password("x", iterations=1000), "salted"
    assert not verify_password("x", "garbage")


def test_generated_passwords_go_to_a_local_file(settings):
    repo = ExcelRepository(settings.paths.workbook)
    assert ensure_default_users(settings, repo)
    assert not ensure_default_users(settings, repo), "created only once"
    text = (settings.paths.data_dir / "initial_credentials.txt").read_text()
    assert "researcher:" in text and "demo:" in text
    assert all(u["password_hash"].startswith("pbkdf2_sha256$") for u in repo.list("users"))


def test_sign_in_and_roles(settings):
    settings = settings.model_copy(update={"researcher_password": "res-pass-1", "demo_password": "demo-pass-1"})
    repo = ExcelRepository(settings.paths.workbook)
    ensure_default_users(settings, repo)
    app.dependency_overrides[settings_dep] = lambda: settings
    app.dependency_overrides[get_repository] = lambda: repo
    try:
        client = TestClient(app)
        assert client.get("/api/auth/me").status_code == 401
        assert client.get("/api/predictions").status_code == 401
        assert client.get("/api/health").status_code == 200, "health stays public"
        bad = client.post("/api/auth/login", json={"username": "demo", "password": "nope"})
        assert bad.status_code == 401 and bad.json()["error"]["code"] == "invalid_credentials"
        ok = client.post("/api/auth/login", json={"username": "demo", "password": "demo-pass-1"})
        assert ok.status_code == 200 and ok.json()["user"]["role"] == "demo"
        assert client.get("/api/predictions").status_code == 200
        assert client.post("/api/models/train", json={}).status_code == 403
        assert client.get("/api/workbook/download").status_code == 403
        client.post("/api/auth/logout")
        assert client.get("/api/auth/me").status_code == 401
        client.post("/api/auth/login", json={"username": "researcher", "password": "res-pass-1"})
        assert client.get("/api/auth/me").json()["user"]["role"] == "researcher"
        assert client.get("/api/workbook/download").status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_password_can_be_reset(settings):
    from app.services.auth_service import authenticate, ensure_default_users, set_password
    from app.storage.excel_repository import ExcelRepository

    repo = ExcelRepository(settings.paths.workbook)
    repo.initialise()
    ensure_default_users(settings, repo)
    set_password(repo, "demo", "a-new-password-123")
    assert authenticate(repo, "demo", "a-new-password-123")["role"] == "demo"
    with pytest.raises(ValueError):
        set_password(repo, "demo", "short")
    with pytest.raises(KeyError):
        set_password(repo, "nobody", "long-enough-password")
