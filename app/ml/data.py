# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\ml\data.py
"""Dataset download, loading, cleaning and the train/test split.

Leakage rule: only *stateless* row-wise cleaning happens here (impossible zeros -> NaN,
duplicate removal). Everything learned from data (imputation medians, scaling) happens
inside the scikit-learn Pipeline, fitted on training data only.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

PIMA_ARFF_COLUMNS = {
    "preg": "Pregnancies",
    "plas": "Glucose",
    "pres": "BloodPressure",
    "skin": "SkinThickness",
    "insu": "Insulin",
    "mass": "BMI",
    "pedi": "DiabetesPedigreeFunction",
    "age": "Age",
    "class": "Outcome",
}


class DataError(Exception):
    """The dataset is missing, malformed or fails validation."""


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _download(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed https URLs
        return response.read()


def parse_arff(raw: bytes) -> pd.DataFrame:
    """Parse a dense ARFF file with numeric and nominal attributes."""
    names: list[str] = []
    rows: list[str] = []
    in_data = False
    for line in raw.decode("utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if in_data:
            rows.append(stripped)
        elif stripped.lower().startswith("@attribute"):
            names.append(stripped.split()[1].strip("'\""))
        elif stripped.lower().startswith("@data"):
            in_data = True
    if not names or not rows:
        raise DataError("ARFF content has no attributes or no data section")
    return pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=names)


def download_pima(settings: Settings | None = None, force: bool = False) -> Path:
    """Download Pima from OpenML (dataset 37), verify its MD5 and write the CSV and a manifest."""
    settings = settings or get_settings()
    settings.ensure_directories()
    target = settings.dataset_path
    if target.exists() and not force:
        return target
    meta = json.loads(_download(settings.data.source_url))["data_set_description"]
    raw = _download(meta["url"])
    expected = meta.get("md5_checksum")
    actual = hashlib.md5(raw).hexdigest()  # noqa: S324 - integrity check against OpenML, not security
    if expected and expected != actual:
        raise DataError(f"Pima checksum mismatch: expected {expected}, got {actual}")
    df = parse_arff(raw).rename(columns=PIMA_ARFF_COLUMNS)
    df["Outcome"] = (df["Outcome"].astype(str).str.strip() == "tested_positive").astype(int)
    df = df[list(PIMA_ARFF_COLUMNS.values())]
    if df.shape != (768, 9):
        raise DataError(f"Unexpected Pima shape {df.shape}; expected (768, 9)")
    df.to_csv(target, index=False)
    manifest = {
        "file": target.name,
        "source": meta["url"],
        "openml_md5": actual,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "rows": int(len(df)),
        "downloaded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (settings.paths.data_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Downloaded Pima: %d rows -> %s", len(df), target)
    return target


# --------------------------------------------------------------------------- #
# Load, validate, clean
# --------------------------------------------------------------------------- #
def validate_schema(df: pd.DataFrame, settings: Settings | None = None) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    settings = settings or get_settings()
    problems: list[str] = []
    expected = settings.data.feature_names + [settings.data.target]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        problems.append(f"Missing columns: {missing}")
        return problems
    for column in expected:
        if not pd.api.types.is_numeric_dtype(df[column]):
            problems.append(f"Column '{column}' must be numeric")
    target_values = set(df[settings.data.target].dropna().unique().tolist())
    if not target_values <= {0, 1}:
        problems.append(f"Target '{settings.data.target}' must contain only 0 and 1; found {sorted(target_values)}")
    if len(df) < 100:
        problems.append(f"At least 100 rows are needed; found {len(df)}")
    return problems


def load_raw(settings: Settings | None = None) -> pd.DataFrame:
    settings = settings or get_settings()
    path = settings.dataset_path
    if not path.exists():
        raise DataError(f"Dataset not found at {path}. Run: python -m app.ml.train (it downloads the data).")
    df = pd.read_csv(path)
    problems = validate_schema(df, settings)
    if problems:
        raise DataError("; ".join(problems))
    return df


@dataclass
class CleaningReport:
    rows_in: int
    zeros_replaced: dict[str, int]
    duplicates_dropped: int
    rows_out: int
    missing_after: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def clean(df: pd.DataFrame, settings: Settings | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Stateless cleaning: impossible zeros -> NaN, drop exact duplicates. Safe before the split."""
    settings = settings or get_settings()
    out = df.copy()
    zeros: dict[str, int] = {}
    for column in settings.data.zero_as_missing:
        mask = out[column] == 0
        zeros[column] = int(mask.sum())
        out[column] = out[column].astype(float).mask(mask, np.nan)
    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    report = CleaningReport(
        rows_in=len(df),
        zeros_replaced=zeros,
        duplicates_dropped=before - len(out),
        rows_out=len(out),
        missing_after={c: int(out[c].isna().sum()) for c in settings.data.feature_names},
    )
    return out, report


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    cleaning: CleaningReport

    @property
    def summary(self) -> dict:
        return {
            "n_train": int(len(self.y_train)),
            "n_test": int(len(self.y_test)),
            "train_positive_rate": float(self.y_train.mean()),
            "test_positive_rate": float(self.y_test.mean()),
        }


def load_split(settings: Settings | None = None) -> DataSplit:
    """Load, clean and split with a stratified, seeded split (identical on every run)."""
    settings = settings or get_settings()
    df, report = clean(load_raw(settings), settings)
    X = df[settings.data.feature_names]
    y = df[settings.data.target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.experiment.test_size, stratify=y, random_state=settings.experiment.random_seed
    )
    return DataSplit(X_train, X_test, y_train, y_test, report)


# --------------------------------------------------------------------------- #
# Patient input validation (shared by the CLI, services and tests)
# --------------------------------------------------------------------------- #
def validate_patient(
    features: dict[str, float | None], settings: Settings | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Validate one patient's raw inputs against config ranges.

    ``None`` means "not measured" and is imputed by the pipeline; 0 in a zero-as-missing column
    is treated the same way. Returns a one-row DataFrame in training column order and warnings.
    Raises ``DataError`` listing every out-of-range or unknown field.
    """
    settings = settings or get_settings()
    specs = settings.data.features
    errors: list[str] = []
    warnings: list[str] = []
    unknown = sorted(set(features) - set(specs))
    if unknown:
        errors.append(f"Unknown features: {unknown}")
    row: dict[str, float] = {}
    for name, spec in specs.items():
        value = features.get(name)
        if value is None or (name in settings.data.zero_as_missing and value == 0):
            row[name] = np.nan
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            errors.append(f"{name}: must be a number")
            continue
        if not spec.min <= value <= spec.max:
            errors.append(f"{name}: must be between {spec.min:g} and {spec.max:g} {spec.unit}")
        row[name] = value
    if errors:
        raise DataError("; ".join(errors))
    imputed = [n for n, v in row.items() if np.isnan(v)]
    if imputed:
        warnings.append(f"Not provided, imputed from training data: {', '.join(imputed)}.")
    return pd.DataFrame([row], columns=list(specs)), warnings
