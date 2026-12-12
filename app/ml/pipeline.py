# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\ml\pipeline.py
"""Model definitions. Each model is a scikit-learn Pipeline: imputer -> [scaler] -> estimator.

Because the imputer is inside the Pipeline, its medians are learned on the training folds
only, so cross-validation and the test set never leak into preprocessing.
Tree models get no scaler: then the model sees the imputed raw values, which lets SHAP's
TreeExplainer explain the tree directly in original clinical units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.core.config import Settings, get_settings

ExplainerKind = Literal["tree", "kernel"]


@dataclass(frozen=True)
class Algorithm:
    key: str
    name: str
    explainer: ExplainerKind
    scaled: bool
    rationale: str


ALGORITHMS: dict[str, Algorithm] = {
    "logistic_regression": Algorithm(
        "logistic_regression",
        "Logistic Regression",
        "kernel",
        True,
        "Transparent linear baseline; its coefficients give an intrinsic explanation to check SHAP against.",
    ),
    "decision_tree": Algorithm(
        "decision_tree",
        "Decision Tree",
        "tree",
        False,
        "Human-readable rules; depth-limited to stay interpretable.",
    ),
    "random_forest": Algorithm(
        "random_forest",
        "Random Forest",
        "tree",
        False,
        "Strong tabular ensemble; exact TreeSHAP is available.",
    ),
    "svm": Algorithm(
        "svm",
        "SVM (RBF, Platt-calibrated)",
        "kernel",
        True,
        "Black-box kernel model; motivates model-agnostic explanation (KernelSHAP, LIME).",
    ),
}


def _estimator(key: str, settings: Settings):
    seed = settings.experiment.random_seed
    weight = settings.experiment.class_weight
    params = dict(getattr(settings.models, key))
    if key == "logistic_regression":
        return LogisticRegression(max_iter=5000, class_weight=weight, random_state=seed, **params)
    if key == "decision_tree":
        return DecisionTreeClassifier(class_weight=weight, random_state=seed, **params)
    if key == "random_forest":
        return RandomForestClassifier(class_weight=weight, random_state=seed, n_jobs=-1, **params)
    if key == "svm":
        # Platt scaling (sigmoid) gives calibrated probabilities; SVC(probability=True) is deprecated.
        svc = SVC(kernel="rbf", class_weight=weight, random_state=seed, **params)
        return CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False)
    raise KeyError(f"Unknown algorithm '{key}'. Choose from {sorted(ALGORITHMS)}")


def build_pipeline(key: str, settings: Settings | None = None) -> Pipeline:
    settings = settings or get_settings()
    algorithm = ALGORITHMS[key]
    steps = [("imputer", SimpleImputer(strategy=settings.experiment.impute_strategy))]
    if algorithm.scaled:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", _estimator(key, settings)))
    return Pipeline(steps)
