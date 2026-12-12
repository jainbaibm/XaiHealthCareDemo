# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\xai\summary.py
"""Plain-language summary generated from the actual prediction and SHAP values."""

from __future__ import annotations

from app.core.config import Settings, get_settings


def _fmt_value(value: float, unit: str) -> str:
    text = f"{value:g}" if abs(value) >= 1 or value == 0 else f"{value:.3f}"
    return f"{text} {unit}" if unit not in ("count", "score") else text


def _pp(value: float) -> str:
    return f"{abs(value) * 100:.1f} percentage points"


def build_summary(prediction: dict, explanation: dict, settings: Settings | None = None) -> dict:
    """Return the summary as separate paragraphs plus a joined text.

    Every number comes from ``prediction`` and ``explanation``; no feature-specific text is
    hard-coded, so the wording stays correct for any patient and any model.
    """
    settings = settings or get_settings()
    top_k = settings.xai.top_k
    contributions = explanation["contributions"]
    increase = [c for c in contributions if c["attribution"] > 0][:top_k]
    decrease = [c for c in contributions if c["attribution"] < 0][:top_k]
    imputed = [c["feature"] for c in contributions if c["imputed"]]

    side = "at or above" if prediction["predicted_class"] else "below"
    what = (
        f"The {prediction['model_name']} model estimates a {prediction['probability']:.0%} probability of "
        f'"{settings.data.positive_label.lower()}". This is {side} the decision threshold of '
        f'{prediction["threshold"]:.0%}, so the result is labelled "{prediction["predicted_label"]}".'
    )

    def describe(items: list[dict], verb: str) -> str:
        return "; ".join(
            f"{c['feature']} = {_fmt_value(c['value'], c['unit'])}{' (imputed)' if c['imputed'] else ''} "
            f"{verb} it by {_pp(c['attribution'])}"
            for c in items
        )

    why_parts = [
        f"Starting from the average model output of {explanation['base_value']:.0%} for the reference "
        "(training) population, the patient's values move the estimate as follows."
    ]
    if increase:
        why_parts.append(f"Largest upward contributions: {describe(increase, 'raised')}.")
    if decrease:
        why_parts.append(f"Largest downward contributions: {describe(decrease, 'lowered')}.")
    why_parts.append(
        f"All {len(contributions)} contributions add up exactly to the final {explanation['model_output']:.0%} "
        f"(additivity gap {explanation['additivity_gap']:.1e})."
    )

    how = (
        "How to read this: each bar shows how much one input moved this model's estimate for this patient, "
        "compared with the average patient in the training data. Longer bars mattered more to the model."
    )
    limits = [
        "Limitations: this shows how the model uses its inputs. It does not show that any feature causes "
        "diabetes, and changing a value in real life would not necessarily change a person's risk.",
        "The model was trained on 768 women of Pima Indian heritage aged 21 or over; it does not generalise "
        "to other populations.",
    ]
    if imputed:
        limits.append(
            f"{', '.join(imputed)} {'was' if len(imputed) == 1 else 'were'} not provided and "
            "replaced by the training median, which is an estimate."
        )
    limits.append(settings.project.disclaimer)

    paragraphs = {"what": what, "why": " ".join(why_parts), "how_to_read": how, "limitations": " ".join(limits)}
    return {**paragraphs, "text": "\n\n".join(paragraphs.values())}
