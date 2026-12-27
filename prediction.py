"""End-to-end real-time hybrid fraud prediction pipeline.

Connects validation -> preprocessing -> rule-based engine -> ML models (RF & XGBoost)
-> explainable risk scoring -> SQLite persistence.
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from typing import Any

import joblib

from config import (
    DEFAULT_RULE_CONFIG,
    INTERNATIONAL_LOCATIONS,
    METRICS_PATH,
    PREPROCESSOR_PATH,
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
)
from database import get_rule_config, save_transaction_result
from fraud_rules import evaluate_rules
from preprocessing import load_preprocessor, transform_single_transaction
from risk_scoring import calculate_risk_score

_BUNDLE_LOCK = threading.Lock()
_CACHED_BUNDLE: dict[str, Any] | None = None


def models_ready() -> bool:
    """Return True when trained model artifacts and metrics JSON exist on disk."""
    return (
        RF_MODEL_PATH.exists()
        and XGB_MODEL_PATH.exists()
        and PREPROCESSOR_PATH.exists()
        and METRICS_PATH.exists()
    )


def load_model_bundle(force_reload: bool = False) -> dict[str, Any]:
    """Load Random Forest, XGBoost, preprocessor, and real evaluation metrics."""
    global _CACHED_BUNDLE
    with _BUNDLE_LOCK:
        if _CACHED_BUNDLE is not None and not force_reload:
            return _CACHED_BUNDLE

        if not models_ready():
            raise FileNotFoundError(
                "Trained model artifacts not found. Run `python train_model.py` first."
            )

        rf_model = joblib.load(RF_MODEL_PATH)
        xgb_model = joblib.load(XGB_MODEL_PATH)
        preprocessor = load_preprocessor(PREPROCESSOR_PATH)
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        _CACHED_BUNDLE = {
            "random_forest": rf_model,
            "xgboost": xgb_model,
            "preprocessor": preprocessor,
            "metrics": metrics,
        }
        return _CACHED_BUNDLE


def validate_transaction_input(raw_tx: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a raw transaction payload before inference."""
    try:
        amount = float(raw_tx.get("amount", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Transaction amount must be a valid number.") from exc

    if amount <= 0:
        raise ValueError("Transaction amount must be greater than ₹0.")
    if amount > 50_000_000:
        raise ValueError("Transaction amount exceeds supported simulator limit (₹5 Crore).")

    try:
        tx_freq_1m = int(raw_tx.get("tx_freq_1m", 1))
        tx_freq_1h = int(raw_tx.get("tx_freq_1h", max(tx_freq_1m, 1)))
        recent_flagged = int(raw_tx.get("recent_flagged_count", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Frequency fields must be whole numbers.") from exc

    if tx_freq_1m < 0 or tx_freq_1h < 0 or recent_flagged < 0:
        raise ValueError("Transaction frequency and alert counts cannot be negative.")

    location = str(raw_tx.get("location", "Mumbai, IN")).strip() or "Mumbai, IN"
    home_location = str(raw_tx.get("home_location", "Mumbai, IN")).strip() or "Mumbai, IN"

    is_intl = int(bool(raw_tx.get("is_international", location in INTERNATIONAL_LOCATIONS)))
    is_unusual_loc = int(
        bool(raw_tx.get("is_unusual_location", is_intl or (location != home_location)))
    )

    ts_raw = raw_tx.get("timestamp")
    if isinstance(ts_raw, datetime):
        ts_str = ts_raw.strftime("%Y-%m-%d %H:%M:%S")
        hour = ts_raw.hour
        day_of_week = ts_raw.weekday()
    elif isinstance(ts_raw, str) and ts_raw.strip():
        ts_str = ts_raw.strip()
        try:
            parsed = datetime.strptime(ts_str[:19], "%Y-%m-%d %H:%M:%S")
            hour = int(raw_tx.get("hour_of_day", parsed.hour))
            day_of_week = int(raw_tx.get("day_of_week", parsed.weekday()))
        except ValueError:
            now = datetime.now()
            hour = int(raw_tx.get("hour_of_day", now.hour))
            day_of_week = int(raw_tx.get("day_of_week", now.weekday()))
    else:
        now = datetime.now()
        hour = int(raw_tx.get("hour_of_day", now.hour))
        day_of_week = int(raw_tx.get("day_of_week", now.weekday()))
        ts_str = now.replace(hour=hour % 24).strftime("%Y-%m-%d %H:%M:%S")

    return {
        "transaction_id": str(raw_tx.get("transaction_id") or f"TXN-{uuid.uuid4().hex[:8].upper()}"),
        "timestamp": ts_str,
        "amount": round(amount, 2),
        "merchant_name": str(raw_tx.get("merchant_name", "Unknown Merchant")).strip() or "Unknown Merchant",
        "merchant_category": str(raw_tx.get("merchant_category", "Online Marketplace")).strip(),
        "location": location,
        "home_location": home_location,
        "channel": str(raw_tx.get("channel", "UPI")).strip(),
        "device_type": str(raw_tx.get("device_type", "Mobile App")).strip(),
        "tx_freq_1m": tx_freq_1m,
        "tx_freq_1h": max(tx_freq_1h, tx_freq_1m),
        "recent_flagged_count": recent_flagged,
        "is_international": is_intl,
        "is_new_device": int(bool(raw_tx.get("is_new_device", 0))),
        "is_unusual_location": is_unusual_loc,
        "hour_of_day": int(hour) % 24,
        "day_of_week": int(day_of_week) % 7,
        "is_simulated": bool(raw_tx.get("is_simulated", True)),
        "source": str(raw_tx.get("source", "manual_sim")),
    }


def predict_transaction(
    raw_tx: dict[str, Any],
    rule_config: dict[str, Any] | None = None,
    active_model: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run validation, preprocessing, rule checks, ML inference, and risk scoring."""
    tx = validate_transaction_input(raw_tx)
    cfg = {**DEFAULT_RULE_CONFIG, **(rule_config if rule_config is not None else get_rule_config())}

    bundle = load_model_bundle()
    preprocessor = bundle["preprocessor"]
    metrics = bundle["metrics"]

    # 1. Rule-based fraud detection
    rule_result = evaluate_rules(tx, config=cfg)

    # 2. Preprocessing & ML predictions from BOTH models for full transparency
    features = transform_single_transaction(tx, preprocessor)
    rf_prob = float(bundle["random_forest"].predict_proba(features)[0, 1])
    xgb_prob = float(bundle["xgboost"].predict_proba(features)[0, 1])

    selected_key = (active_model or cfg.get("active_model") or metrics.get("recommended_model", "xgboost")).lower()
    if selected_key not in {"random_forest", "xgboost"}:
        selected_key = "xgboost"

    if selected_key == "random_forest":
        ml_prob = rf_prob
        ml_label = "Random Forest"
        threshold = float(metrics["models"]["random_forest"]["decision_threshold"])
    else:
        ml_prob = xgb_prob
        ml_label = "XGBoost"
        threshold = float(metrics["models"]["xgboost"]["decision_threshold"])

    # 3. Hybrid explainable risk scoring (0-100)
    risk_result = calculate_risk_score(
        ml_probability=ml_prob,
        rule_result=rule_result,
        model_name=ml_label,
        decision_threshold=threshold,
        config=cfg,
    )

    result: dict[str, Any] = {
        **risk_result,
        "ml_model_used": ml_label,
        "rf_probability": round(rf_prob, 4),
        "xgb_probability": round(xgb_prob, 4),
        "ml_probability": round(ml_prob, 4),
        "decision_threshold": round(threshold, 4),
        "rule_score": float(rule_result["rule_score"]),
        "triggered_rules": rule_result["triggered_rules"],
        "rule_summary": rule_result["summary"],
    }
    return tx, result


def predict_and_store_transaction(
    raw_tx: dict[str, Any],
    rule_config: dict[str, Any] | None = None,
    active_model: str | None = None,
) -> dict[str, Any]:
    """Run real-time hybrid detection and persist transaction + deduplicated alert in SQLite."""
    tx, result = predict_transaction(raw_tx, rule_config=rule_config, active_model=active_model)
    db_info = save_transaction_result(tx, result)
    return {
        "transaction": tx,
        "prediction": result,
        "db": db_info,
    }
