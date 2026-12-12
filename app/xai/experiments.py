# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\xai\experiments.py
"""Explanation-quality experiments (the research contribution).

RQ1 Agreement   - Do SHAP and LIME rank the same features as important for the same patient?
                  Per test patient: Spearman and Kendall correlation of |attribution|, top-k
                  Jaccard overlap, sign agreement on SHAP's top-k. Compared across the four models
                  with a Friedman test and Holm-corrected pairwise Wilcoxon tests.
RQ2 Stability   - (a) Repeatability: LIME with different random seeds; SHAP with bootstrap-resampled
                  background data. Mean pairwise rank correlation / top-k overlap per patient.
                  (b) Sensitivity: local Lipschitz estimate max ||phi(x) - phi(x')|| / ||z(x) - z(x')||
                  for small input noise (z = standardised inputs). Lower = more robust.
                  SHAP vs LIME compared per model with paired Wilcoxon tests (Holm-corrected).
RQ3 Faithfulness- Deletion test: replace features with the training median in order of claimed
                  importance and track |f(x_k) - f(x)|. Area under that curve (mean over k=1..8):
                  higher = the method found the features that actually move the model. Baseline:
                  random orders. Paired Wilcoxon tests, Holm-corrected.

Run:  python -m app.xai.experiments            (all RQs, about 10 minutes on a laptop CPU)
      python -m app.xai.experiments --rq rq1
Results: outputs/experiments/<rq>.json and one summary row per model/metric in the workbook.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import Settings, get_settings
from app.ml.pipeline import ALGORITHMS
from app.ml.predict import load_bundle, load_split_artifact, load_summary
from app.xai.lime_explainer import lime_values
from app.xai.shap_explainer import shap_batch, shap_with_resampled_background
from app.xai.stats import describe, friedman_with_posthoc, holm, rank_agreement, wilcoxon

logger = logging.getLogger(__name__)
RQS = ("rq1", "rq2", "rq3")
TITLES = {
    "rq1": "Agreement between SHAP and LIME",
    "rq2": "Stability of explanations",
    "rq3": "Faithfulness (deletion test)",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _algorithms(settings: Settings, algorithms: list[str] | None) -> list[str]:
    trained = list(load_summary(settings)["models"])
    return [a for a in (algorithms or list(ALGORITHMS)) if a in trained]


def _attributions(X: pd.DataFrame, algorithm: str, settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    shap_values, _ = shap_batch(X, algorithm, settings)
    lime = lime_values(X, algorithm, settings.experiment.random_seed, settings)
    return shap_values, lime


# --------------------------------------------------------------------------- #
# RQ1
# --------------------------------------------------------------------------- #
def run_rq1(settings: Settings, algorithms: list[str] | None = None, cache: dict | None = None) -> dict:
    split = load_split_artifact(settings)
    X = split.X_test
    k = settings.xai.top_k
    per_model, spearman_by_model = {}, {}
    for algo in _algorithms(settings, algorithms):
        started = time.perf_counter()
        S, L = cache[algo] if cache and algo in cache else _attributions(X, algo, settings)
        if cache is not None:
            cache[algo] = (S, L)
        rows = [rank_agreement(S[i], L[i], k) for i in range(len(X))]
        frame = pd.DataFrame(rows)
        spearman_by_model[algo] = frame["spearman"].to_numpy()
        per_model[algo] = {
            "name": ALGORITHMS[algo].name,
            "metrics": {m: describe(frame[m]) for m in frame.columns},
            "per_patient": {m: frame[m].round(4).tolist() for m in ("spearman", "jaccard_top_k")},
            "top_feature_match": float(np.mean(np.argmax(np.abs(S), 1) == np.argmax(np.abs(L), 1))),
            "seconds": round(time.perf_counter() - started, 1),
        }
    return {
        "rq": "rq1",
        "title": TITLES["rq1"],
        "question": "Do SHAP and LIME identify the same important features for the same patient?",
        "n_patients": int(len(X)),
        "top_k": k,
        "models": per_model,
        "test": {"metric": "spearman", **friedman_with_posthoc(spearman_by_model, settings.research.alpha)},
        "notes": [
            "Rank correlations use |attribution|, so they compare importance order, not direction; sign_top_k covers direction.",
            "LIME uses one fixed seed here; its seed-to-seed variation is measured in RQ2.",
        ],
    }


# --------------------------------------------------------------------------- #
# RQ2
# --------------------------------------------------------------------------- #
def _pairwise_stability(runs: list[np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per patient: mean pairwise Spearman and top-k Jaccard across repeated runs."""
    n = runs[0].shape[0]
    rho, jac = np.zeros(n), np.zeros(n)
    pairs = list(combinations(range(len(runs)), 2))
    for i in range(n):
        agreements = [rank_agreement(runs[a][i], runs[b][i], k) for a, b in pairs]
        rho[i] = np.nanmean([g["spearman"] for g in agreements])
        jac[i] = np.mean([g["jaccard_top_k"] for g in agreements])
    return rho, jac


def _lipschitz(X: pd.DataFrame, explain, algorithm: str, settings: Settings) -> np.ndarray:
    """Local Lipschitz estimate per patient under small Gaussian input noise."""
    bundle = load_bundle(algorithm, settings)
    split = load_split_artifact(settings)
    imputer = bundle["pipeline"].named_steps["imputer"]
    train = pd.DataFrame(imputer.transform(split.X_train[X.columns]), columns=X.columns)
    sd = train.std().to_numpy()
    lo = np.array([settings.data.features[f].min for f in X.columns])
    hi = np.array([settings.data.features[f].max for f in X.columns])
    rng = np.random.default_rng(settings.experiment.random_seed)
    base = imputer.transform(X)
    R = settings.research.perturbation_repeats
    noisy = (
        np.repeat(base, R, axis=0)
        + rng.normal(0, settings.research.perturbation_scale, (len(base) * R, base.shape[1])) * sd
    )
    noisy = np.clip(noisy, lo, hi)
    phi_x = explain(pd.DataFrame(base, columns=X.columns))
    phi_n = explain(pd.DataFrame(noisy, columns=X.columns))
    out = np.zeros(len(base))
    for i in range(len(base)):
        block = slice(i * R, (i + 1) * R)
        d_phi = np.linalg.norm(phi_n[block] - phi_x[i], axis=1)
        d_x = np.linalg.norm((noisy[block] - base[i]) / sd, axis=1)
        out[i] = float(np.max(d_phi / np.maximum(d_x, 1e-12)))
    return out


def run_rq2(settings: Settings, algorithms: list[str] | None = None) -> dict:
    split = load_split_artifact(settings)
    r = settings.research
    n = min(r.stability_patients, len(split.X_test))
    X = split.X_test.sample(n, random_state=settings.experiment.random_seed)
    k = settings.xai.top_k
    seeds = [settings.experiment.random_seed + s for s in range(r.stability_seeds)]
    per_model, raw_p = {}, {}
    for algo in _algorithms(settings, algorithms):
        started = time.perf_counter()
        lime_runs = [lime_values(X, algo, s, settings) for s in seeds]
        shap_runs = [shap_with_resampled_background(X, algo, s, settings) for s in seeds]
        lime_rho, lime_jac = _pairwise_stability(lime_runs, k)
        shap_rho, shap_jac = _pairwise_stability(shap_runs, k)
        shap_lip = _lipschitz(X, lambda D, a=algo: shap_batch(D, a, settings)[0], algo, settings)
        lime_lip = _lipschitz(
            X, lambda D, a=algo: lime_values(D, a, settings.experiment.random_seed, settings), algo, settings
        )
        tests = {"repeatability_spearman": wilcoxon(shap_rho, lime_rho), "lipschitz": wilcoxon(shap_lip, lime_lip)}
        for name, t in tests.items():
            raw_p[(algo, name)] = t["p"]
        per_model[algo] = {
            "name": ALGORITHMS[algo].name,
            "shap": {
                "repeatability_spearman": describe(shap_rho),
                "repeatability_jaccard": describe(shap_jac),
                "lipschitz": describe(shap_lip),
            },
            "lime": {
                "repeatability_spearman": describe(lime_rho),
                "repeatability_jaccard": describe(lime_jac),
                "lipschitz": describe(lime_lip),
            },
            "tests": tests,
            "per_patient": {"shap_lipschitz": shap_lip.round(4).tolist(), "lime_lipschitz": lime_lip.round(4).tolist()},
            "seconds": round(time.perf_counter() - started, 1),
        }
    adjusted = holm({f"{a}|{m}": p for (a, m), p in raw_p.items()})
    for algo, name in raw_p:
        t = per_model[algo]["tests"][name]
        t["p_holm"] = adjusted[f"{algo}|{name}"]
        t["significant"] = t["p_holm"] < r.alpha
    return {
        "rq": "rq2",
        "title": TITLES["rq2"],
        "question": "Do explanations stay the same when the method is re-run, and when the input changes very slightly?",
        "n_patients": n,
        "seeds": seeds,
        "perturbation": {"scale_of_feature_sd": r.perturbation_scale, "repeats": r.perturbation_repeats},
        "models": per_model,
        "notes": [
            "Repeatability: LIME is re-run with different random seeds; SHAP (deterministic for a given background) "
            "is re-run with bootstrap-resampled background data. These are different sources of variation; both are "
            "what a user would see if the analysis were repeated.",
            "Lipschitz: higher means a tiny change in the input changes the explanation a lot (less robust). "
            "median_difference in the tests is SHAP minus LIME.",
        ],
    }


# --------------------------------------------------------------------------- #
# RQ3
# --------------------------------------------------------------------------- #
def _deletion_auc(pipeline, X_imp: np.ndarray, baseline: np.ndarray, orders: np.ndarray, columns) -> np.ndarray:
    """orders: (n_patients, n_orders, n_features). Returns AUC per patient and order."""
    n, n_orders, p = orders.shape
    rows = np.repeat(X_imp[:, None, None, :], n_orders, axis=1).repeat(p, axis=2)  # n, o, k, p
    for step in range(p):
        mask = np.zeros((n, n_orders, p), dtype=bool)
        idx = orders[:, :, : step + 1]
        np.put_along_axis(mask, idx, True, axis=2)
        rows[:, :, step, :] = np.where(mask, baseline, X_imp[:, None, :])
    flat = pd.DataFrame(rows.reshape(-1, p), columns=columns)
    prob = pipeline.predict_proba(flat)[:, 1].reshape(n, n_orders, p)
    original = pipeline.predict_proba(pd.DataFrame(X_imp, columns=columns))[:, 1]
    return np.abs(prob - original[:, None, None]).mean(axis=2)


def run_rq3(settings: Settings, algorithms: list[str] | None = None, cache: dict | None = None) -> dict:
    split = load_split_artifact(settings)
    X = split.X_test
    rng = np.random.default_rng(settings.experiment.random_seed)
    per_model, raw_p = {}, {}
    for algo in _algorithms(settings, algorithms):
        started = time.perf_counter()
        bundle = load_bundle(algo, settings)
        pipeline = bundle["pipeline"]
        imputer = pipeline.named_steps["imputer"]
        X_imp = imputer.transform(X[bundle["feature_names"]])
        baseline = imputer.statistics_
        S, L = cache[algo] if cache and algo in cache else _attributions(X, algo, settings)
        if cache is not None:
            cache[algo] = (S, L)
        p = S.shape[1]
        shap_order = np.argsort(-np.abs(S), axis=1)[:, None, :]
        lime_order = np.argsort(-np.abs(L), axis=1)[:, None, :]
        R = settings.research.random_order_repeats
        random_order = np.array([[rng.permutation(p) for _ in range(R)] for _ in range(len(X))])
        auc_shap = _deletion_auc(pipeline, X_imp, baseline, shap_order, bundle["feature_names"])[:, 0]
        auc_lime = _deletion_auc(pipeline, X_imp, baseline, lime_order, bundle["feature_names"])[:, 0]
        auc_random = _deletion_auc(pipeline, X_imp, baseline, random_order, bundle["feature_names"]).mean(axis=1)
        tests = {
            "shap_vs_random": wilcoxon(auc_shap, auc_random),
            "lime_vs_random": wilcoxon(auc_lime, auc_random),
            "shap_vs_lime": wilcoxon(auc_shap, auc_lime),
        }
        for name, t in tests.items():
            raw_p[(algo, name)] = t["p"]
        per_model[algo] = {
            "name": ALGORITHMS[algo].name,
            "auc": {"shap": describe(auc_shap), "lime": describe(auc_lime), "random": describe(auc_random)},
            "share_beating_random": {
                "shap": float(np.mean(auc_shap > auc_random)),
                "lime": float(np.mean(auc_lime > auc_random)),
            },
            "tests": tests,
            "per_patient": {
                "shap": auc_shap.round(4).tolist(),
                "lime": auc_lime.round(4).tolist(),
                "random": auc_random.round(4).tolist(),
            },
            "seconds": round(time.perf_counter() - started, 1),
        }
    adjusted = holm({f"{a}|{m}": p for (a, m), p in raw_p.items()})
    for algo, name in raw_p:
        t = per_model[algo]["tests"][name]
        t["p_holm"] = adjusted[f"{algo}|{name}"]
        t["significant"] = t["p_holm"] < settings.research.alpha
    return {
        "rq": "rq3",
        "title": TITLES["rq3"],
        "question": "When the features an explanation calls most important are removed first, does the model's output change the most?",
        "n_patients": int(len(X)),
        "random_orders": settings.research.random_order_repeats,
        "baseline": "training-set median of each feature",
        "models": per_model,
        "notes": [
            "AUC = mean absolute change in predicted probability over k = 1..8 removed features; higher = more faithful.",
            "Replacing values with the median can create unusual combinations of inputs (off-manifold); this affects all "
            "methods equally but means the test is an approximation.",
        ],
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
RUNNERS = {"rq1": run_rq1, "rq2": run_rq2, "rq3": run_rq3}


def result_path(rq: str, settings: Settings):
    return settings.paths.outputs_dir / "experiments" / f"{rq}.json"


def load_result(rq: str, settings: Settings | None = None) -> dict | None:
    settings = settings or get_settings()
    path = result_path(rq, settings)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def summary_rows(result: dict) -> list[dict[str, Any]]:
    """Compact rows for the workbook's experiments sheet."""
    rows = []
    for algo, m in result["models"].items():
        if result["rq"] == "rq1":
            items = {f"{k}_mean": v["mean"] for k, v in m["metrics"].items()}
        elif result["rq"] == "rq2":
            items = {f"{meth}_{k}_mean": v["mean"] for meth in ("shap", "lime") for k, v in m[meth].items()}
        else:
            items = {f"auc_{k}_mean": v["mean"] for k, v in m["auc"].items()}
        rows += [{"algorithm": algo, "metric": k, "value": v} for k, v in items.items()]
    return rows


def run(rqs: list[str] | None = None, settings: Settings | None = None, algorithms: list[str] | None = None) -> dict:
    settings = settings or get_settings()
    summary = load_summary(settings)
    model_ids = {k: r["model_id"] for k, r in summary["models"].items()}
    cache: dict = {}
    results = {}
    for rq in rqs or list(RQS):
        started_at, t0 = _now(), time.perf_counter()
        runner = RUNNERS[rq]
        result = runner(settings, algorithms, cache) if rq in ("rq1", "rq3") else runner(settings, algorithms)
        result.update(
            started_at=started_at,
            finished_at=_now(),
            seconds=round(time.perf_counter() - t0, 1),
            model_ids={a: model_ids[a] for a in result["models"]},
            settings={
                "xai": settings.xai.model_dump(),
                "research": settings.research.model_dump(),
                "seed": settings.experiment.random_seed,
            },
        )
        path = result_path(rq, settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1, allow_nan=True), encoding="utf-8")
        logger.info("%s finished in %.0f s", rq, result["seconds"])
        results[rq] = result
    return results


def main(argv: list[str] | None = None) -> int:
    from app.core.logging import setup_logging

    setup_logging()
    parser = argparse.ArgumentParser(description="Run the explanation-quality experiments (RQ1-RQ3).")
    parser.add_argument("--rq", nargs="*", choices=RQS, default=list(RQS))
    parser.add_argument("--models", nargs="*", choices=list(ALGORITHMS))
    args = parser.parse_args(argv)
    results = run(args.rq, algorithms=args.models)
    for rq, r in results.items():
        print(f"\n{rq.upper()}: {r['title']} ({r['seconds']} s, n={r['n_patients']})")
        for m in r["models"].values():
            if rq == "rq1":
                s = m["metrics"]
                print(
                    f"  {m['name'][:28]:<28} spearman {s['spearman']['mean']:.3f} +/- {s['spearman']['sd']:.3f}  "
                    f"top-{r['top_k']} jaccard {s['jaccard_top_k']['mean']:.3f}  sign {s['sign_top_k']['mean']:.3f}  "
                    f"same top feature {m['top_feature_match']:.2f}"
                )
            elif rq == "rq2":
                print(
                    f"  {m['name'][:28]:<28} repeat rho SHAP {m['shap']['repeatability_spearman']['mean']:.3f} "
                    f"LIME {m['lime']['repeatability_spearman']['mean']:.3f} | Lipschitz median SHAP "
                    f"{m['shap']['lipschitz']['median']:.3f} LIME {m['lime']['lipschitz']['median']:.3f} "
                    f"(p_holm {m['tests']['lipschitz']['p_holm']:.2g})"
                )
            else:
                a = m["auc"]
                print(
                    f"  {m['name'][:28]:<28} AUC SHAP {a['shap']['mean']:.4f} LIME {a['lime']['mean']:.4f} "
                    f"random {a['random']['mean']:.4f} | p_holm SHAP>rand {m['tests']['shap_vs_random']['p_holm']:.2g} "
                    f"SHAP vs LIME {m['tests']['shap_vs_lime']['p_holm']:.2g}"
                )
        if rq == "rq1":
            t = r["test"]
            print(f"  Friedman across models (spearman): chi2={t['statistic']:.2f}, p={t['p']:.2g}, n={t['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
