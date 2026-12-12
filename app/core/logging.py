# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\core\logging.py
"""Logging set-up: console plus a rotating file in logs/.

Privacy rule: never pass patient feature values to a logger. Log identifiers, counts and
error types only.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from app.core.config import get_settings

_CONFIGURED = False


def setup_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    settings = get_settings()
    settings.ensure_directories()
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    file_handler = RotatingFileHandler(
        settings.paths.logs_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(file_handler)
    for noisy in ("matplotlib", "shap", "PIL", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True
