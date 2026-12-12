# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\experiment_service.py
"""Run the explanation-quality experiments and record summary rows in the workbook."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.storage.base import BaseRepository, new_id
from app.xai import experiments

logger = logging.getLogger(__name__)


def record(result: dict, settings: Settings, repo: BaseRepository) -> int:
    """Add one row per model and metric for a finished run (idempotent per run)."""
    existing = repo.list("experiments", {"rq": result["rq"], "started_at": result["started_at"]}, limit=1)
    if existing:
        return 0
    rows = [
        {
            "experiment_id": new_id(),
            "model_id": result["model_ids"].get(r["algorithm"], ""),
            "rq": result["rq"],
            "status": "done",
            "metric": r["metric"],
            "value": r["value"],
            "details_json": f'{{"algorithm": "{r["algorithm"]}", "n_patients": {result["n_patients"]}}}',
            "result_path": f"outputs/experiments/{result['rq']}.json",
            "started_at": result["started_at"],
            "finished_at": result["finished_at"],
        }
        for r in experiments.summary_rows(result)
    ]
    repo.write(add={"experiments": rows})
    return len(rows)


def sync_from_disk(settings: Settings, repo: BaseRepository) -> int:
    added = 0
    for rq in experiments.RQS:
        result = experiments.load_result(rq, settings)
        if result:
            added += record(result, settings, repo)
    return added


def run_and_record(settings: Settings, repo: BaseRepository, rqs: list[str]) -> dict:
    results = experiments.run(rqs, settings)
    rows = sum(record(r, settings, repo) for r in results.values())
    return {"completed": list(results), "seconds": {k: r["seconds"] for k, r in results.items()}, "workbook_rows": rows}


def status(settings: Settings) -> dict:
    items = []
    for rq in experiments.RQS:
        result = experiments.load_result(rq, settings)
        items.append(
            {
                "rq": rq,
                "title": experiments.TITLES[rq],
                "available": bool(result),
                "finished_at": result.get("finished_at") if result else None,
                "seconds": result.get("seconds") if result else None,
            }
        )
    return {"items": items, "disclaimer": settings.project.disclaimer}


def get(settings: Settings, rq: str) -> dict:
    result = experiments.load_result(rq, settings)
    if not result:
        raise NotFoundError(
            f"{rq.upper()} has not been run yet. Run it from the Research screen or: python -m app.xai.experiments --rq {rq}"
        )
    return {**result, "disclaimer": settings.project.disclaimer}
