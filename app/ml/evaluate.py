# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\ml\evaluate.py
"""Metrics, decision-threshold choice and recall-first model selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "fnr", "roc_auc", "pr_auc", "brier"]


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """All requested metrics. Threshold-free: roc_auc, pr_auc, brier. FNR = 1 - recall."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = recall_score(y_true, y_pred, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fnr": float(1 - recall),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def mean_sd(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    return {
        m: {
            "mean": float(np.mean([f[m] for f in fold_metrics])),
            "sd": float(np.std([f[m] for f in fold_metrics], ddof=1)),
        }
        for m in METRICS
    }


@dataclass
class ThresholdChoice:
    threshold: float
    eligible: bool
    recall: float
    precision: float
    reason: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def choose_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, min_recall: float, min_precision: float
) -> ThresholdChoice:
    """Recall-first threshold on out-of-fold predictions.

    Among grid thresholds with recall >= min_recall and precision >= min_precision, take the one
    with the highest recall (ties: higher precision). If none qualifies, the model is not
    eligible and the threshold with the best precision among those reaching min_recall is kept
    for reporting (or, failing that, the one with the highest recall).
    """
    y_true = np.asarray(y_true).astype(int)
    rows = []
    for t in THRESHOLD_GRID:
        y_pred = (y_prob >= t).astype(int)
        rows.append(
            (float(t), recall_score(y_true, y_pred, zero_division=0), precision_score(y_true, y_pred, zero_division=0))
        )
    eligible = [r for r in rows if r[1] >= min_recall and r[2] >= min_precision]
    if eligible:
        t, rec, prec = max(eligible, key=lambda r: (r[1], r[2], r[0]))
        return ThresholdChoice(
            t,
            True,
            rec,
            prec,
            f"Highest out-of-fold recall ({rec:.3f}) with precision {prec:.3f} >= {min_precision:.2f}.",
        )
    reaching = [r for r in rows if r[1] >= min_recall]
    if reaching:
        t, rec, prec = max(reaching, key=lambda r: (r[2], r[0]))
        reason = f"No threshold reaches precision {min_precision:.2f} at recall {min_recall:.2f}; best precision there is {prec:.3f}."
    else:
        t, rec, prec = max(rows, key=lambda r: (r[1], r[2]))
        reason = f"No threshold reaches recall {min_recall:.2f}."
    return ThresholdChoice(t, False, rec, prec, reason)


def select_model(candidates: dict[str, dict], tie_tolerance: float) -> tuple[str, str]:
    """Pick the model to deploy.

    ``candidates[key]`` must contain ``threshold`` (ThresholdChoice dict) and ``cv`` (mean/sd metrics).
    Rule: among eligible models, highest out-of-fold recall at the chosen threshold; models
    within ``tie_tolerance`` of the best are compared by CV PR-AUC, then by lower Brier score.
    If no model is eligible, the highest CV PR-AUC is chosen and the reason says so.
    """
    eligible = {k: c for k, c in candidates.items() if c["threshold"]["eligible"]}
    if not eligible:
        key = max(candidates, key=lambda k: candidates[k]["cv"]["pr_auc"]["mean"])
        return key, (
            "No model met the screening target; selected the highest CV PR-AUC "
            f"({candidates[key]['cv']['pr_auc']['mean']:.3f}). Treat as not fit for the screening goal."
        )
    best_recall = max(c["threshold"]["recall"] for c in eligible.values())
    tied = {k: c for k, c in eligible.items() if best_recall - c["threshold"]["recall"] <= tie_tolerance}
    key = max(tied, key=lambda k: (tied[k]["cv"]["pr_auc"]["mean"], -tied[k]["cv"]["brier"]["mean"]))
    c = tied[key]
    reason = (
        f"Eligible models: {sorted(eligible)}. Highest out-of-fold recall {c['threshold']['recall']:.3f} at threshold "
        f"{c['threshold']['threshold']:.2f} with precision {c['threshold']['precision']:.3f}"
    )
    if len(tied) > 1:
        reason += (
            f"; tie within {tie_tolerance} among {sorted(tied)} broken by CV PR-AUC ({c['cv']['pr_auc']['mean']:.3f})"
        )
    return key, reason + "."


def bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, rounds: int = 1000, seed: int = 42
) -> dict[str, list[float]]:
    """Percentile 95% CIs for test-set recall, precision, ROC-AUC and PR-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {"recall": [], "precision": [], "roc_auc": [], "pr_auc": []}
    for _ in range(rounds):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        if yt.min() == yt.max():
            continue
        pred = yp >= threshold
        samples["recall"].append(recall_score(yt, pred, zero_division=0))
        samples["precision"].append(precision_score(yt, pred, zero_division=0))
        samples["roc_auc"].append(roc_auc_score(yt, yp))
        samples["pr_auc"].append(average_precision_score(yt, yp))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> dict[str, list[float]]:
    observed, predicted = calibration_curve(y_true, y_prob, n_bins=bins, strategy="quantile")
    return {"predicted": predicted.tolist(), "observed": observed.tolist()}
