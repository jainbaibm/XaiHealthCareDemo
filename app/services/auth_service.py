# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\auth_service.py
"""Users, roles and the first-run accounts.

Roles: ``researcher`` (everything, including training, experiments, upload, workbook download)
and ``demo`` (try patients, view results and history). Passwords are stored only as PBKDF2
hashes in the users sheet. On first run, if the sheet is empty, two accounts are created with
the passwords from .env (XAI_RESEARCHER_PASSWORD / XAI_DEMO_PASSWORD); if those are empty,
random passwords are generated and written to data/initial_credentials.txt (git-ignored,
never logged).
"""

from __future__ import annotations

import logging
import secrets
import time

from app.core.config import Settings
from app.core.security import hash_password, verify_password
from app.services.jobs import utc_now
from app.storage.base import BaseRepository, new_id

logger = logging.getLogger(__name__)
ROLES = ("researcher", "demo")
_DUMMY_HASH = hash_password(secrets.token_hex(8))  # equalises timing for unknown usernames


def public_user(row: dict) -> dict:
    return {"user_id": row["user_id"], "username": row["username"], "role": row["role"]}


def ensure_default_users(settings: Settings, repo: BaseRepository) -> bool:
    """Create the researcher and demo accounts when no user exists. Returns True if created."""
    if repo.list("users", limit=1):
        return False
    accounts = {"researcher": settings.researcher_password, "demo": settings.demo_password}
    generated = {}
    rows = []
    for username, password in accounts.items():
        if not password:
            password = secrets.token_urlsafe(9)
            generated[username] = password
        rows.append(
            {
                "user_id": new_id(),
                "username": username,
                "password_hash": hash_password(password),
                "role": username,
                "created_at": utc_now(),
            }
        )
    repo.write(add={"users": rows})
    if generated:
        path = settings.paths.data_dir / "initial_credentials.txt"
        lines = [
            "Initial accounts for the XAI demo (keep this file private; delete it after noting the passwords).",
            "",
        ]
        lines += [f"{u}: {p}" for u, p in generated.items()]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.warning("Created default accounts; generated passwords are in %s", path)
    return True


def authenticate(repo: BaseRepository, username: str, password: str) -> dict | None:
    rows = repo.list("users", {"username": username}, limit=1)
    if not rows:
        verify_password(password, _DUMMY_HASH)
        time.sleep(0.3)
        return None
    if not verify_password(password, rows[0].get("password_hash") or ""):
        time.sleep(0.3)  # slows down guessing
        return None
    return public_user(rows[0])


def set_password(repo: BaseRepository, username: str, password: str) -> None:
    """Replace a user's password hash (used by ``python -m app.reset_password``)."""
    if len(password) < 10:
        raise ValueError("Use at least 10 characters.")
    rows = repo.list("users", {"username": username}, limit=1)
    if not rows:
        raise KeyError(f"No user named {username!r}.")
    repo.update("users", rows[0]["user_id"], {"password_hash": hash_password(password)})
