# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\preflight.py
"""Demo-day readiness check. Run:  .venv\\Scripts\\python.exe -m app.preflight

Checks that everything the demo needs is on this laptop, then runs a full smoke test
(predict -> SHAP -> LIME -> HTML and PDF report) with every network connection blocked,
which proves the app needs no internet. The smoke test writes only to a temporary copy of
the workbook, so the real history is not touched. No patient values are printed.

Exit code 0 = ready (warnings allowed), 1 = at least one FAIL.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import re
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

from app.core.config import PROJECT_ROOT, Settings, get_settings

OK, WARN, FAIL = "PASS", "WARN", "FAIL"
results: list[tuple[str, str, str]] = []

# The synthetic examples shown in the UI (app/static/js/app.js); not records of real people.
EXAMPLES = {
    "Example A": {
        "Pregnancies": 4,
        "Glucose": 165,
        "BloodPressure": 80,
        "SkinThickness": 32,
        "Insulin": None,
        "BMI": 36.0,
        "DiabetesPedigreeFunction": 0.7,
        "Age": 48,
    },
    "Example B": {
        "Pregnancies": 1,
        "Glucose": 92,
        "BloodPressure": 68,
        "SkinThickness": 22,
        "Insulin": 70,
        "BMI": 23.5,
        "DiabetesPedigreeFunction": 0.25,
        "Age": 26,
    },
    "Example C": {
        "Pregnancies": 2,
        "Glucose": 128,
        "BloodPressure": 74,
        "SkinThickness": None,
        "Insulin": None,
        "BMI": 31.2,
        "DiabetesPedigreeFunction": 0.45,
        "Age": 35,
    },
}


def check(name: str, status: str, detail: str = "") -> None:
    results.append((status, name, detail))
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def check_python() -> None:
    v = sys.version_info
    status = OK if (v.major, v.minor) == (3, 11) else FAIL
    check("Python 3.11 interpreter", status, f"{sys.version.split()[0]} at {sys.executable}")


def check_packages() -> None:
    wrong = []
    for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)", line.strip())
        if not m:
            continue
        name, pinned = m.groups()
        try:
            installed = md.version(name)
        except md.PackageNotFoundError:
            wrong.append(f"{name} missing")
            continue
        if installed != pinned:
            wrong.append(f"{name} {installed} (pinned {pinned})")
    check("Pinned packages installed", FAIL if wrong else OK, "; ".join(wrong) or "all match requirements.txt")


def check_dataset(settings: Settings) -> None:
    path = settings.dataset_path
    manifest_path = settings.paths.data_dir / "dataset_manifest.json"
    if not path.exists():
        check("Dataset file", FAIL, f"{path} missing (download once while online: python -m app.ml.train)")
        return
    if not manifest_path.exists():
        check("Dataset checksum", WARN, "no dataset_manifest.json to compare against")
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    status = OK if digest == manifest.get("sha256") else FAIL
    check("Dataset checksum (SHA-256)", status, f"{manifest.get('rows')} rows, {digest[:12]}...")


def check_models(settings: Settings) -> list[str]:
    summary_path = settings.paths.models_dir / "training_summary.json"
    if not summary_path.exists():
        check("Trained models", FAIL, "models/training_summary.json missing: python -m app.ml.train")
        return []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    algorithms = list(summary.get("models", {}))
    missing = [a for a in algorithms if not (settings.paths.models_dir / f"{a}.joblib").exists()]
    check(
        "Trained models",
        FAIL if missing or not algorithms else OK,
        f"{len(algorithms)} models; selected {summary.get('selected_model')}"
        + (f"; missing {missing}" if missing else ""),
    )
    no_cache = [a for a in algorithms if not (settings.paths.outputs_dir / "global" / f"{a}.json").exists()]
    check("Cached global explanations", FAIL if no_cache else OK, f"missing {no_cache}" if no_cache else "all models")
    return algorithms


def check_experiments(settings: Settings) -> None:
    from app.xai.experiments import RQS, result_path

    missing = [rq for rq in RQS if not result_path(rq, settings).exists()]
    detail = (
        f"missing {missing}: run python -m app.xai.experiments (about 10 min)" if missing else "RQ1-RQ3 results present"
    )
    check("Experiment results", WARN if missing else OK, detail)


def check_frontend() -> None:
    static = PROJECT_ROOT / "app" / "static"
    vendor = ["vendor/bootstrap.min.css", "vendor/bootstrap.bundle.min.js", "vendor/chart.umd.js"]
    missing = [v for v in vendor if not (static / v).exists()]
    external = []
    for f in [static / "index.html", *static.glob("js/*.js"), *static.glob("css/*.css")]:
        for url in re.findall(
            r"""(?:src|href|url\()\s*=?\s*["']?(https?://[^"')\s]+)""", f.read_text(encoding="utf-8")
        ):
            external.append(f"{f.name}: {url}")
    ok = not missing and not external
    check(
        "Frontend assets are local",
        OK if ok else FAIL,
        "; ".join(missing + external) or "Bootstrap and Chart.js vendored, no CDN links",
    )


def check_workbook(settings: Settings) -> None:
    wb = settings.paths.workbook
    lock = wb.parent / f"~${wb.name}"
    if lock.exists():
        check("Workbook not open in Excel", FAIL, f"close {wb.name} in Excel (lock file {lock.name} present)")
    elif not wb.exists():
        check("Workbook", WARN, "not created yet; the server creates it on start")
    else:
        check("Workbook", OK, f"{wb.name}, {wb.stat().st_size // 1024} KB (unencrypted: keep on this laptop)")


def check_env(settings: Settings) -> None:
    if not (PROJECT_ROOT / ".env").exists() or not settings.secret_key:
        check("XAI_SECRET_KEY set in .env", WARN, "not set: sign-ins are lost whenever the server restarts")
    elif settings.secret_key.startswith("change-me"):
        check("XAI_SECRET_KEY set in .env", WARN, "still the example value; replace it")
    else:
        check("XAI_SECRET_KEY set in .env", OK)


def check_users(settings: Settings) -> None:
    import pandas as pd

    wb = settings.paths.workbook
    if not wb.exists():
        return
    try:
        users = pd.read_excel(wb, sheet_name="users")
    except Exception:  # noqa: BLE001 - only reported
        check("Sign-in accounts", WARN, "users sheet unreadable; created on server start")
        return
    roles = sorted(set(users.get("role", [])))
    status = OK if {"researcher", "demo"} <= set(roles) else WARN
    creds = settings.paths.data_dir / "initial_credentials.txt"
    note = " (generated passwords are in data/initial_credentials.txt)" if creds.exists() else ""
    check("Sign-in accounts", status, f"roles: {', '.join(roles) or 'none'}{note}")


def check_port(port: int = 8000) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        in_use = s.connect_ex(("127.0.0.1", port)) == 0
    check(f"Port {port}", WARN if in_use else OK, "already in use (server running already?)" if in_use else "free")


class _NetworkBlocked(RuntimeError):
    pass


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _block_network():
    """Refuse every connection to a non-loopback address; returns a function that restores them.

    Loopback stays allowed because Windows' asyncio event loop talks to itself over 127.0.0.1.
    """
    original = socket.socket.connect, socket.socket.connect_ex, socket.create_connection

    def _host(address) -> str:
        return str(address[0]) if isinstance(address, tuple) else str(address)

    def guard(fn):
        def wrapper(*args, **kwargs):
            address = args[1] if fn is not original[2] else args[0]
            if _host(address) not in LOOPBACK:
                raise _NetworkBlocked(f"network access to {_host(address)} attempted during offline smoke test")
            return fn(*args, **kwargs)

        return wrapper

    socket.socket.connect = guard(original[0])  # type: ignore[method-assign]
    socket.socket.connect_ex = guard(original[1])  # type: ignore[method-assign]
    socket.create_connection = guard(original[2])  # type: ignore[assignment]

    def restore() -> None:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection = original  # type: ignore[method-assign]

    return restore


def smoke_test(settings: Settings, algorithms: list[str], backup_dir: Path | None = None) -> None:
    """Predict, explain, compare with LIME and build both reports, offline, on a temp workbook.

    With ``backup_dir``, also saves HTML and PDF reports for every example (demo fallback).
    """
    import warnings

    warnings.filterwarnings("ignore", message=".*httpx.*")
    from fastapi.testclient import TestClient

    from app.api.auth import current_user
    from app.api.deps import get_jobs, get_repository, settings_dep
    from app.main import app
    from app.services.experiment_service import sync_from_disk as sync_experiments
    from app.services.jobs import JobManager
    from app.services.training_service import sync_from_disk
    from app.storage.excel_repository import ExcelRepository

    if not algorithms:
        check("Offline smoke test", FAIL, "skipped: no trained models")
        return
    tmp = Path(tempfile.mkdtemp(prefix="xai_preflight_"))
    restore = _block_network()
    try:
        temp_settings = settings.model_copy(deep=True)
        temp_settings.paths.workbook = tmp / "xai_store.xlsx"
        repo = ExcelRepository(temp_settings.paths.workbook, disclaimer=settings.project.disclaimer)
        repo.initialise()
        sync_from_disk(temp_settings, repo)
        sync_experiments(temp_settings, repo)
        app.dependency_overrides[settings_dep] = lambda: temp_settings
        app.dependency_overrides[get_repository] = lambda: repo
        app.dependency_overrides[get_jobs] = JobManager
        app.dependency_overrides[current_user] = lambda: {
            "user_id": "u-preflight",
            "username": "preflight",
            "role": "demo",
        }
        client = TestClient(app)  # no context manager: start-up hooks would touch the real workbook

        steps = []
        t0 = time.perf_counter()
        assert client.get("/").status_code == 200, "home page not served"
        r = client.post(
            "/api/predictions", json={"synthetic_patient_id": "PREFLIGHT-A", "features": EXAMPLES["Example A"]}
        )
        assert r.status_code == 201, f"prediction returned {r.status_code}"
        body = r.json()
        assert "not a diagnostic tool" in body["disclaimer"]
        steps.append(f"predict+SHAP {time.perf_counter() - t0:.1f}s")
        pid = body["prediction_id"]

        t1 = time.perf_counter()
        r = client.post(f"/api/predictions/{pid}/lime")
        assert r.status_code == 200, f"LIME returned {r.status_code}"
        steps.append(f"LIME {time.perf_counter() - t1:.1f}s")

        r = client.get(f"/api/reports/{pid}?format=html")
        assert r.status_code == 200 and "not a diagnostic tool" in r.text, "HTML report failed"
        r = client.get(f"/api/reports/{pid}?format=pdf")
        assert r.status_code == 200 and r.content[:4] == b"%PDF", "PDF report failed"
        steps.append("HTML+PDF reports")

        for path in ("/api/explanations/global", "/api/experiments", "/api/dataset/eda"):
            assert client.get(path).status_code == 200, f"{path} failed"
        steps.append("global, research, data screens")
        if backup_dir is not None:
            backup_dir.mkdir(parents=True, exist_ok=True)
            for name, features in EXAMPLES.items():
                slug = name.lower().replace(" ", "_")
                r = client.post(
                    "/api/predictions", json={"synthetic_patient_id": f"DEMO-{slug[-1].upper()}", "features": features}
                )
                assert r.status_code == 201, f"{name}: prediction returned {r.status_code}"
                pid = r.json()["prediction_id"]
                assert client.post(f"/api/predictions/{pid}/lime").status_code == 200, f"{name}: LIME failed"
                (backup_dir / f"report_{slug}.html").write_text(
                    client.get(f"/api/reports/{pid}?format=html").text, encoding="utf-8"
                )
                (backup_dir / f"report_{slug}.pdf").write_bytes(client.get(f"/api/reports/{pid}?format=pdf").content)
            steps.append(f"backup reports written to {backup_dir.relative_to(PROJECT_ROOT)}")
        check("Offline smoke test (network blocked)", OK, "; ".join(steps))
    except _NetworkBlocked as exc:
        check("Offline smoke test (network blocked)", FAIL, str(exc))
    except AssertionError as exc:
        check("Offline smoke test (network blocked)", FAIL, str(exc))
    finally:
        restore()
        from app.main import app as _app

        _app.dependency_overrides.clear()
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Demo-day readiness check (offline).")
    parser.add_argument(
        "--backup", action="store_true", help="also save HTML/PDF reports for Examples A-C to docs/demo_backup/"
    )
    args = parser.parse_args(argv)
    print("Preflight check - research demonstration, not a diagnostic tool.\n")
    settings = get_settings()
    check_python()
    check_packages()
    check_dataset(settings)
    algorithms = check_models(settings)
    check_experiments(settings)
    check_frontend()
    check_workbook(settings)
    check_users(settings)
    check_env(settings)
    check_port()
    smoke_test(settings, algorithms, PROJECT_ROOT / "docs" / "demo_backup" if args.backup else None)
    fails = sum(s == FAIL for s, _, _ in results)
    warns = sum(s == WARN for s, _, _ in results)
    print(f"\n{'NOT READY' if fails else 'READY'}: {fails} fail, {warns} warning(s).")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
