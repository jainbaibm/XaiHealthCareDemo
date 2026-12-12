# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\tests\test_data.py
"""Data loading, cleaning, splitting and patient validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.ml.data import DataError, clean, load_raw, load_split, validate_patient, validate_schema


def test_zeros_become_missing_with_known_counts(settings):
    df, report = clean(load_raw(settings), settings)
    assert report.zeros_replaced == {"Glucose": 5, "BloodPressure": 35, "SkinThickness": 227, "Insulin": 374, "BMI": 11}
    assert report.rows_out == 768
    for column in settings.data.zero_as_missing:
        assert (df[column] == 0).sum() == 0
    assert df["Pregnancies"].eq(0).sum() > 0, "zero pregnancies is valid and must be kept"


def test_split_is_stratified_and_reproducible(settings):
    a, b = load_split(settings), load_split(settings)
    assert a.summary["n_train"] == 614 and a.summary["n_test"] == 154
    assert abs(a.summary["train_positive_rate"] - a.summary["test_positive_rate"]) < 0.01
    pd.testing.assert_index_equal(a.X_test.index, b.X_test.index)
    assert set(a.X_train.index).isdisjoint(a.X_test.index)


def test_schema_validation_reports_problems(settings):
    df = load_raw(settings)
    assert validate_schema(df, settings) == []
    broken = df.drop(columns=["Glucose"])
    assert "Missing columns" in validate_schema(broken, settings)[0]
    bad_target = df.assign(Outcome=df["Outcome"] + 1)
    assert any("only 0 and 1" in p for p in validate_schema(bad_target, settings))


def test_patient_validation_ranges_and_imputation(settings, patient):
    X, warnings = validate_patient(patient, settings)
    assert list(X.columns) == settings.data.feature_names
    assert np.isnan(X.loc[0, "Insulin"]) and "Insulin" in warnings[0]
    X0, _ = validate_patient({**patient, "BMI": 0}, settings)
    assert np.isnan(X0.loc[0, "BMI"]), "BMI = 0 is impossible and must be treated as missing"
    with pytest.raises(DataError) as err:
        validate_patient({**patient, "Glucose": 1000, "Age": 5, "Height": 170}, settings)
    message = str(err.value)
    assert "Glucose" in message and "Age" in message and "Height" in message
