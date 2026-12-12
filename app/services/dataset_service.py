# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\dataset_service.py
"""CSV upload (validation only) and exploratory data analysis.

Uploaded files are validated against the expected schema; only the 8 features and the target
are kept (any other column, such as a name or record number, is dropped before saving), and the
file is stored under data/uploads/ (git-ignored). Uploads are for inspection (EDA) and for
checking new data; the demo trains only on the configured public dataset, so an upload can never
silently change the model.
"""

from __future__ import annotations

import hashlib
import io
import re

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.errors import AppError, NotFoundError
from app.ml.data import clean, load_raw, validate_schema
from app.services.jobs import utc_now
from app.storage.base import BaseRepository, new_id

MAX_BYTES = 5 * 1024 * 1024
BINS = 12


def _upload_dir(settings: Settings):
    path = settings.paths.data_dir / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def upload_csv(settings: Settings, repo: BaseRepository, filename: str, content: bytes) -> dict:
    if len(content) > MAX_BYTES:
        raise AppError(413, "file_too_large", "The file is larger than 5 MB.")
    if not filename.lower().endswith(".csv"):
        raise AppError(415, "unsupported_file", "Upload a .csv file.")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise AppError(422, "invalid_csv", f"The file could not be read as CSV ({type(exc).__name__}).") from exc
    problems = validate_schema(df, settings)
    if problems:
        raise AppError(
            422, "invalid_data", "The file does not match the expected columns.", [{"message": p} for p in problems]
        )
    columns = settings.data.feature_names + [settings.data.target]
    dropped = [c for c in df.columns if c not in columns]
    df = df[columns]
    out_of_range = {
        f: int(
            ((df[f] < spec.min) | (df[f] > spec.max)).sum() - (df[f] == 0).sum() * (f in settings.data.zero_as_missing)
        )
        for f, spec in settings.data.features.items()
    }
    dataset_id = new_id()
    stored = df.to_csv(index=False).encode("utf-8")
    (_upload_dir(settings) / f"{dataset_id}.csv").write_bytes(stored)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", filename)[:80]
    row = {
        "dataset_id": dataset_id,
        "name": f"Upload: {safe_name}",
        "file": f"data/uploads/{dataset_id}.csv",
        "source_url": "uploaded by researcher",
        "sha256": hashlib.sha256(stored).hexdigest(),
        "n_rows": int(len(df)),
        "n_positive": int(df[settings.data.target].sum()),
        "created_at": utc_now(),
    }
    repo.write(add={"datasets": [row]})
    return {
        "dataset": row,
        "dropped_columns": dropped,
        "values_outside_valid_range": {k: v for k, v in out_of_range.items() if v > 0},
        "note": "Validated and stored for exploration. Models are trained only on the configured public dataset.",
        "disclaimer": settings.project.disclaimer,
    }


def list_datasets(settings: Settings, repo: BaseRepository) -> dict:
    rows = repo.list("datasets")
    return {
        "items": [{k: r[k] for k in ("dataset_id", "name", "n_rows", "n_positive", "created_at")} for r in rows],
        "disclaimer": settings.project.disclaimer,
    }


def _load(settings: Settings, repo: BaseRepository, dataset_id: str | None) -> tuple[pd.DataFrame, str]:
    if not dataset_id:
        return load_raw(settings), "Pima Indians Diabetes (training data)"
    row = repo.get("datasets", dataset_id)
    if not row:
        raise NotFoundError(f"Dataset {dataset_id} not found")
    path = settings.paths.data_dir / "uploads" / f"{dataset_id}.csv"
    if not path.exists():  # the registered public dataset
        return load_raw(settings), row["name"]
    return pd.read_csv(path), row["name"]


def eda(settings: Settings, repo: BaseRepository, dataset_id: str | None = None) -> dict:
    raw, name = _load(settings, repo, dataset_id)
    df, report = clean(raw, settings)
    target = settings.data.target
    y = df[target]
    features = []
    for f, spec in settings.data.features.items():
        values = df[f]
        present = values.dropna()
        edges = (
            np.histogram_bin_edges(present, bins=BINS) if len(present) else np.linspace(spec.min, spec.max, BINS + 1)
        )
        counts = {
            label: np.histogram(values[(y == cls) & values.notna()], bins=edges)[0].astype(int).tolist()
            for cls, label in ((0, "negative"), (1, "positive"))
        }
        by_class = {}
        for cls, label in ((0, "negative"), (1, "positive")):
            v = values[y == cls].dropna()
            by_class[label] = {
                "median": float(v.median()) if len(v) else None,
                "q1": float(v.quantile(0.25)) if len(v) else None,
                "q3": float(v.quantile(0.75)) if len(v) else None,
                "n": int(len(v)),
            }
        features.append(
            {
                "feature": f,
                "unit": spec.unit,
                "description": spec.description,
                "missing": int(values.isna().sum()),
                "missing_share": float(values.isna().mean()),
                "zero_as_missing": f in settings.data.zero_as_missing,
                "min": float(present.min()) if len(present) else None,
                "max": float(present.max()) if len(present) else None,
                "bin_edges": [float(e) for e in edges],
                "counts": counts,
                "by_class": by_class,
            }
        )
    columns = settings.data.feature_names + [target]
    corr = df[columns].corr(method="spearman", min_periods=30)
    return {
        "name": name,
        "n_rows": int(len(df)),
        "class_balance": {
            settings.data.negative_label: int((y == 0).sum()),
            settings.data.positive_label: int((y == 1).sum()),
        },
        "labels": {"negative": settings.data.negative_label, "positive": settings.data.positive_label},
        "cleaning": report.to_dict(),
        "features": features,
        "correlation": {
            "columns": columns,
            "matrix": [[None if pd.isna(v) else round(float(v), 3) for v in row] for row in corr.to_numpy()],
        },
        "notes": [
            "Spearman correlations use pairwise-complete rows (missing values excluded).",
            "Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing.",
        ],
        "disclaimer": settings.project.disclaimer,
    }
