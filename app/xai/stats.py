# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\xai\stats.py
"""Small statistics helpers for the explanation-quality experiments."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats


def rank_agreement(a: np.ndarray, b: np.ndarray, k: int) -> dict[str, float]:
    """Agreement between two attribution vectors for one patient.

    spearman / kendall: rank correlation of |attribution| (importance order, sign ignored);
    nan when one vector is constant (e.g. all zero).
    jaccard_top_k: overlap of the k most important features.
    sign_top_k: share of a's top-k features whose sign is the same in b.
    """
    abs_a, abs_b = np.abs(a), np.abs(b)
    with np.errstate(all="ignore"):
        rho = stats.spearmanr(abs_a, abs_b).statistic if abs_a.std() and abs_b.std() else np.nan
        tau = stats.kendalltau(abs_a, abs_b).statistic if abs_a.std() and abs_b.std() else np.nan
    top_a, top_b = set(np.argsort(-abs_a)[:k]), set(np.argsort(-abs_b)[:k])
    sign = float(np.mean([np.sign(a[i]) == np.sign(b[i]) for i in top_a]))
    return {
        "spearman": float(rho),
        "kendall": float(tau),
        "jaccard_top_k": len(top_a & top_b) / len(top_a | top_b),
        "sign_top_k": sign,
    }


def describe(values) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return {
            "mean": float("nan"),
            "sd": float("nan"),
            "median": float("nan"),
            "q1": float("nan"),
            "q3": float("nan"),
            "n": 0,
        }
    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "median": float(np.median(x)),
        "q1": float(np.percentile(x, 25)),
        "q3": float(np.percentile(x, 75)),
        "n": int(len(x)),
    }


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone)."""
    keys = sorted(pvalues, key=pvalues.get)
    m, running, adjusted = len(keys), 0.0, {}
    for i, key in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvalues[key]))
        adjusted[key] = running
    return adjusted


def wilcoxon(a, b) -> dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test, ignoring pairs with a missing value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    diff = a - b
    if len(diff) < 5 or np.allclose(diff, 0):
        return {
            "statistic": float("nan"),
            "p": 1.0,
            "median_difference": float(np.median(diff)) if len(diff) else 0.0,
            "n": int(len(diff)),
        }
    result = stats.wilcoxon(a, b, zero_method="wilcox")
    return {
        "statistic": float(result.statistic),
        "p": float(result.pvalue),
        "median_difference": float(np.median(diff)),
        "n": int(len(diff)),
    }


def friedman_with_posthoc(groups: dict[str, np.ndarray], alpha: float) -> dict:
    """Friedman test across related samples, then pairwise Wilcoxon with Holm correction (Demsar, 2006)."""
    names = list(groups)
    matrix = np.column_stack([np.asarray(groups[n], float) for n in names])
    matrix = matrix[~np.isnan(matrix).any(axis=1)]
    result: dict = {"groups": names, "n": int(len(matrix))}
    if len(matrix) < 5 or len(names) < 3:
        result.update(statistic=float("nan"), p=1.0, pairwise=[])
        return result
    fr = stats.friedmanchisquare(*matrix.T)
    result.update(statistic=float(fr.statistic), p=float(fr.pvalue))
    pairs = {
        f"{x} vs {y}": wilcoxon(matrix[:, names.index(x)], matrix[:, names.index(y)]) for x, y in combinations(names, 2)
    }
    adjusted = holm({k: v["p"] for k, v in pairs.items()})
    result["pairwise"] = [
        {"pair": k, **v, "p_holm": adjusted[k], "significant": adjusted[k] < alpha} for k, v in pairs.items()
    ]
    return result
