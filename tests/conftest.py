# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\conftest.py
"""Shared fixtures: an isolated workspace with a copy of the dataset and a fast training run."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT, Settings

DATASET = PROJECT_ROOT / "data" / "pima_diabetes.csv"


def make_settings(root: Path) -> Settings:
    """Settings pointing at ``root``; reduced CV and repeats so the suite stays fast."""
    if not DATASET.exists():
        pytest.skip("data/pima_diabetes.csv missing: run `python -m app.ml.train` once (needs internet).")
    (root / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy(DATASET, root / "data" / "pima_diabetes.csv")
    return Settings(
        paths={
            "data_dir": root / "data",
            "models_dir": root / "models",
            "outputs_dir": root / "outputs",
            "logs_dir": root / "logs",
            "workbook": root / "data" / "xai_store.xlsx",
        },
        experiment={"random_seed": 42, "test_size": 0.2, "cv_folds": 3, "cv_repeats": 1},
        xai={"permutation_repeats": 2, "lime_num_samples": 500},
        research={"stability_patients": 6, "stability_seeds": 2, "perturbation_repeats": 2, "random_order_repeats": 5},
    )


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture(scope="session")
def trained(tmp_path_factory) -> tuple[Settings, dict]:
    """All four models trained once per test session (global explanations computed in tests)."""
    from app.ml.train import train_all

    settings = make_settings(tmp_path_factory.mktemp("workspace"))
    summary = train_all(settings=settings, compute_global=False)
    return settings, summary


@pytest.fixture()
def patient() -> dict:
    return {
        "Pregnancies": 6,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": None,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50,
    }
