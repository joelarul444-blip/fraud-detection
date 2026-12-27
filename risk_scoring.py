"""Hybrid explainable risk scoring engine combining ML probabilities and rule signals."""

from __future__ import annotations

from typing import Any

from config import DEFAULT_RULE_CONFIG, RISK_LABELS


def calculate_risk_score(
    ml_probability: float,
    rule_result: dict[str, Any],
    model_name: str = "XGBoost",
    decision_threshold: float = 0.50,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Blend ML probability and rule-based score into an explainable 0-100 risk score.

    Classification:
    - 0-30   : Low Risk (Normal)
    - 31-70  : Medium Risk (Suspicious)
    - 71-100 : High Risk (Fraudulent)
    """
    cfg = {**DEFAULT_RULE_CONFIG, **(config or {})}
    ml_weight = float(min(0.95, max(0.05, cfg.get("ml_weight", 0.60))))
    rule_weight = 1.0 - ml_weight

    low_max = int(cfg.get("low_risk_max", 30))
    medium_max = int(cfg.get("medium_risk_max", 70))

    ml_prob_clamped = float(min(1.0, max(0.0, ml_probability)))
    ml_score = ml_prob_clamped * 100.0
    rule_score = float(min(100.0, max(0.0, rule_result.get("rule_score", 0.0))))

    blended = (ml_weight * ml_score) + (rule_weight * rule_score)

    # Safety floor when multiple severe rule anomalies co-occur
    high_sev_count = int(rule_result.get("high_severity_count", 0))
    if high_sev_count >= 3:
        blended = max(blended, 78.0)
    elif ml_prob_clamped >= 0.90:
        blended = max(blended, 74.0)

    risk_score = int(round(min(100.0, max(0.0, blended))))

    if risk_score <= low_max:
        risk_level = "Low Risk"
    elif risk_score <= medium_max:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"

    status_label = RISK_LABELS[risk_level]
    ml_flag = ml_prob_clamped >= decision_threshold

    reasons: list[str] = []
    if ml_flag:
        reasons.append(
            f"{model_name} predicted high fraud likelihood ({ml_prob_clamped:.1%}, threshold {decision_threshold:.0%})."
        )
    elif ml_prob_clamped >= 0.25:
        reasons.append(
            f"{model_name} flagged moderate anomaly probability ({ml_prob_clamped:.1%})."
        )

    for rule in rule_result.get("triggered_rules", []):
        reasons.append(f"[{rule['code']}] {rule['name']}: {rule['detail']}")

    if not reasons:
        reasons.append(
            f"Transaction matches normal patterns ({model_name} probability {ml_prob_clamped:.1%}, no rule triggers)."
        )

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "status_label": status_label,
        "ml_component": round(ml_weight * ml_score, 1),
        "rule_component": round(rule_weight * rule_score, 1),
        "ml_weight": round(ml_weight, 2),
        "rule_weight": round(rule_weight, 2),
        "ml_predicted_fraud": bool(ml_flag),
        "reasons": reasons,
        "summary_reason": reasons[0],
    }
