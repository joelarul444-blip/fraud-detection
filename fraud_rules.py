"""Configurable rule-based fraud detection engine.

Each rule produces an explainable structured signal with a severity weight.
The combined rule risk score is capped at 100.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from config import DEFAULT_RULE_CONFIG


@dataclass
class TriggeredRule:
    """A single rule-based fraud signal fired on a transaction."""

    code: str
    name: str
    weight: int
    severity: str  # "low" | "medium" | "high"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_rules(
    tx: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all configured fraud detection rules on a transaction.

    Parameters
    ----------
    tx : dict
        Normalized transaction fields.
    config : dict, optional
        Threshold overrides; defaults to ``DEFAULT_RULE_CONFIG``.

    Returns
    -------
    dict
        ``rule_score`` (0-100), ``triggered_rules`` (list of dicts),
        ``high_severity_count`` (int), and ``summary`` (str).
    """
    cfg = {**DEFAULT_RULE_CONFIG, **(config or {})}

    amount = float(tx.get("amount", 0.0) or 0.0)
    tx_freq_1m = int(tx.get("tx_freq_1m", 1) or 1)
    recent_flagged = int(tx.get("recent_flagged_count", 0) or 0)
    is_intl = bool(tx.get("is_international", 0))
    is_unusual_loc = bool(tx.get("is_unusual_location", 0))
    is_new_device = bool(tx.get("is_new_device", 0))
    hour = int(tx.get("hour_of_day", 12)) % 24
    category = str(tx.get("merchant_category", ""))
    location = str(tx.get("location", "Unknown"))
    home_location = str(tx.get("home_location", "Unknown"))

    high_amt_thr = float(cfg.get("high_amount_threshold", 50000.0))
    max_tx_min = int(cfg.get("max_tx_per_minute", 3))
    max_recent_susp = int(cfg.get("max_recent_suspicious", 2))
    night_amt_thr = float(cfg.get("night_amount_threshold", 20000.0))

    triggered: list[TriggeredRule] = []

    # Rule 1: High transaction amount (> ₹50,000 default)
    if amount > high_amt_thr * 2.5:
        triggered.append(
            TriggeredRule(
                code="R01",
                name="Extreme transaction amount",
                weight=38,
                severity="high",
                detail=f"Amount ₹{amount:,.0f} is more than 2.5x the ₹{high_amt_thr:,.0f} threshold.",
            )
        )
    elif amount > high_amt_thr:
        triggered.append(
            TriggeredRule(
                code="R01",
                name="High transaction amount",
                weight=26,
                severity="medium",
                detail=f"Amount ₹{amount:,.0f} exceeds the ₹{high_amt_thr:,.0f} rule threshold.",
            )
        )

    # Rule 2: Rapid velocity (> 3 transactions within 1 minute default)
    if tx_freq_1m > max_tx_min + 2:
        triggered.append(
            TriggeredRule(
                code="R02",
                name="Severe velocity burst",
                weight=34,
                severity="high",
                detail=f"{tx_freq_1m} transactions in 1 minute (limit: {max_tx_min}).",
            )
        )
    elif tx_freq_1m > max_tx_min:
        triggered.append(
            TriggeredRule(
                code="R02",
                name="High transaction frequency",
                weight=24,
                severity="medium",
                detail=f"{tx_freq_1m} transactions within 1 minute (limit: {max_tx_min}).",
            )
        )

    # Rule 3: Unusual geographical location / international mismatch
    if is_intl:
        triggered.append(
            TriggeredRule(
                code="R03",
                name="International transaction",
                weight=28,
                severity="high",
                detail=f"Transaction originated from {location} (outside home region {home_location}).",
            )
        )
    elif is_unusual_loc:
        triggered.append(
            TriggeredRule(
                code="R03",
                name="Unusual location mismatch",
                weight=20,
                severity="medium",
                detail=f"Location {location} differs from typical home location {home_location}.",
            )
        )

    # Rule 4: Multiple suspicious transactions in a short window
    if recent_flagged >= max_recent_susp:
        triggered.append(
            TriggeredRule(
                code="R04",
                name="Repeated suspicious activity",
                weight=30,
                severity="high",
                detail=f"{recent_flagged} prior suspicious transactions in recent window (limit: {max_recent_susp}).",
            )
        )
    elif recent_flagged == 1 and max_recent_susp >= 2:
        triggered.append(
            TriggeredRule(
                code="R04",
                name="Prior recent alert",
                weight=10,
                severity="low",
                detail="1 suspicious transaction recorded in the recent monitoring window.",
            )
        )

    # Rule 5: Late-night high-value transaction
    is_night = hour in {0, 1, 2, 3, 4, 5, 23}
    if is_night and amount > night_amt_thr:
        triggered.append(
            TriggeredRule(
                code="R05",
                name="Late-night high-value activity",
                weight=18,
                severity="medium",
                detail=f"₹{amount:,.0f} transacted at {hour:02d}:00 hrs (above night limit ₹{night_amt_thr:,.0f}).",
            )
        )

    # Rule 6: Unrecognized device combined with elevated risk
    if is_new_device and (is_unusual_loc or is_intl or amount > night_amt_thr):
        triggered.append(
            TriggeredRule(
                code="R06",
                name="New device risk combination",
                weight=18,
                severity="medium",
                detail="Unrecognized device used alongside elevated amount or location anomaly.",
            )
        )

    # Rule 7: Elevated-risk merchant category with large amount
    if category in {"Crypto & Forex", "Wire Transfer", "Luxury & Jewelry"} and amount >= night_amt_thr:
        triggered.append(
            TriggeredRule(
                code="R07",
                name="High-risk merchant category",
                weight=14,
                severity="low",
                detail=f"Large transfer (₹{amount:,.0f}) in elevated-risk category '{category}'.",
            )
        )

    raw_score = sum(rule.weight for rule in triggered)
    rule_score = float(min(100, max(0, raw_score)))
    high_count = sum(1 for r in triggered if r.severity == "high")

    if not triggered:
        summary = "No rule thresholds triggered."
    else:
        summary = "; ".join(r.name for r in triggered[:3])
        if len(triggered) > 3:
            summary += f" (+{len(triggered) - 3} more)"

    return {
        "rule_score": round(rule_score, 2),
        "triggered_rules": [r.to_dict() for r in triggered],
        "high_severity_count": high_count,
        "summary": summary,
    }
