"""Shared cached helpers, formatters, and UI chrome builders."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from config import METRICS_PATH
from database import get_rule_config
from prediction import load_model_bundle, models_ready


def format_inr(value: float) -> str:
    """Format a rupee amount compactly using Indian digit grouping style."""
    abs_val = abs(float(value))
    sign = "-" if value < 0 else ""
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{abs_val:,.0f}"


def risk_badge_md(risk_level: str) -> str:
    """Return a muted inline Streamlit badge with icon + text (not color-only)."""
    if risk_level == "High Risk":
        return ":red-badge[:material/error: High Risk]"
    if risk_level == "Medium Risk":
        return ":orange-badge[:material/warning: Medium Risk]"
    return ":green-badge[:material/check_circle: Low Risk]"


def status_badge_md(status_label: str) -> str:
    """Return an inline status badge for Normal / Suspicious / Fraudulent."""
    if status_label == "Fraudulent":
        return ":red-badge[:material/gpp_bad: Fraudulent]"
    if status_label == "Suspicious":
        return ":orange-badge[:material/visibility: Suspicious]"
    return ":green-badge[:material/verified_user: Normal]"


def card_header(title: str, caption: str | None = None) -> None:
    """Render a calm, consistent card heading with optional subtle caption."""
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)


@st.cache_resource(show_spinner="Loading fraud detection models...")
def get_cached_model_bundle() -> dict[str, Any]:
    """Cache loaded ML models and preprocessor across reruns."""
    return load_model_bundle()


@st.cache_data(ttl="30s", max_entries=4, show_spinner=False)
def get_cached_metrics() -> dict[str, Any] | None:
    """Load persisted evaluation metrics JSON."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def ensure_models_or_stop() -> bool:
    """Check if model artifacts exist and display actionable instructions if not."""
    if models_ready():
        return True
    st.error(
        "Trained models are missing. Run `python train_model.py` in the project directory, then refresh this page.",
        title="Model artifacts not found",
        icon=":material/model_training:",
    )
    return False


def format_rules_text(rules: Any) -> str:
    """Format triggered rules JSON list into a readable single-line summary."""
    if not isinstance(rules, list) or not rules:
        return "None"
    return " · ".join(f"{r.get('code', '')} {r.get('name', '')}".strip() for r in rules[:3]) + (
        f" (+{len(rules) - 3})" if len(rules) > 3 else ""
    )


def build_transaction_display_df(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a clean, human-readable DataFrame view for Streamlit tables."""
    if df.empty:
        return df

    view = pd.DataFrame(
        {
            "transaction_id": df["transaction_id"].astype(str),
            "timestamp": df["timestamp"].astype(str),
            "merchant_name": df["merchant_name"].astype(str),
            "merchant_category": df["merchant_category"].astype(str),
            "amount": pd.to_numeric(df["amount"], errors="coerce").fillna(0.0),
            "location": df["location"].astype(str),
            "channel": df["channel"].astype(str),
            "risk_score": pd.to_numeric(df["risk_score"], errors="coerce").fillna(0).astype(int),
            "risk_level": df["risk_level"].astype(str),
            "status_label": df["status_label"].astype(str),
            "ml_prob_pct": (pd.to_numeric(df["ml_probability"], errors="coerce").fillna(0.0) * 100.0).round(1),
            "rule_score": pd.to_numeric(df["rule_score"], errors="coerce").fillna(0.0).round(1),
            "admin_decision": df["admin_decision"].astype(str),
            "origin": df["source"].map(
                {
                    "live_sim": "Simulated (Live)",
                    "manual_sim": "Simulated (Manual)",
                    "seed": "Simulated (Seed)",
                    "batch": "Batch Import",
                }
            ).fillna("Simulated"),
        }
    )
    return view


def render_transaction_detail_dialog(tx: dict[str, Any]) -> None:
    """Render detailed explainability breakdown for one transaction."""
    risk_level = str(tx.get("risk_level", "Low Risk"))
    risk_score = int(tx.get("risk_score", 0))
    status_label = str(tx.get("status_label", "Normal"))

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"### `{tx['transaction_id']}`")
        st.markdown(f"{risk_badge_md(risk_level)} &nbsp; {status_badge_md(status_label)}")

    if tx.get("is_simulated", 1):
        st.caption(":material/science: Simulated transaction for demonstration — not real banking data.")

    with st.grid(4, gap="small"):
        st.metric("Risk score", f"{risk_score} / 100", border=True, height="stretch")
        st.metric("Amount", format_inr(float(tx.get("amount", 0))), border=True, height="stretch")
        st.metric("ML probability", f"{float(tx.get('ml_probability', 0)) * 100:.1f}%", border=True, height="stretch")
        st.metric("Rule score", f"{float(tx.get('rule_score', 0)):.0f} / 100", border=True, height="stretch")

    st.table(
        {
            "Merchant": f"{tx.get('merchant_name', '')} ({tx.get('merchant_category', '')})",
            "Timestamp": str(tx.get("timestamp", "")),
            "Location": f"{tx.get('location', '')}  (Home: {tx.get('home_location', '')})",
            "Channel / Device": f"{tx.get('channel', '')} · {tx.get('device_type', '')}",
            "Velocity": f"{tx.get('tx_freq_1m', 1)} tx/min · {tx.get('tx_freq_1h', 1)} tx/hr · {tx.get('recent_flagged_count', 0)} recent alerts",
            "Flags": (
                f"International: {'Yes' if tx.get('is_international') else 'No'} · "
                f"Unusual location: {'Yes' if tx.get('is_unusual_location') else 'No'} · "
                f"New device: {'Yes' if tx.get('is_new_device') else 'No'}"
            ),
            "Model scores": (
                f"Active: {tx.get('ml_model_used', 'XGBoost')} · "
                f"XGBoost: {float(tx.get('xgb_probability', 0)) * 100:.1f}% · "
                f"Random Forest: {float(tx.get('rf_probability', 0)) * 100:.1f}%"
            ),
            "Admin decision": str(tx.get("admin_decision", "Pending")),
        },
        border="horizontal",
        width="stretch",
        alt="Transaction metadata and risk attributes",
    )

    st.markdown("**Detection reasons**")
    reasons = tx.get("reasons", [])
    if isinstance(reasons, str):
        try:
            reasons = json.loads(reasons)
        except json.JSONDecodeError:
            reasons = [reasons]
    for reason in reasons:
        st.markdown(f"- {reason}")

    rules = tx.get("triggered_rules", [])
    if isinstance(rules, str):
        try:
            rules = json.loads(rules)
        except json.JSONDecodeError:
            rules = []
    if rules:
        st.markdown("**Triggered rules**")
        rules_df = pd.DataFrame(rules)[["code", "name", "severity", "weight", "detail"]]
        st.dataframe(
            rules_df,
            hide_index=True,
            column_config={
                "code": st.column_config.TextColumn("Code", width="small"),
                "name": st.column_config.TextColumn("Rule"),
                "severity": st.column_config.TextColumn("Severity", width="small"),
                "weight": st.column_config.NumberColumn("Weight", format="+%d"),
                "detail": st.column_config.TextColumn("Explanation"),
            },
            alt="Rule signals triggered for this transaction",
        )


def render_rule_config_summary_caption() -> None:
    """Compact one-line caption summarizing active thresholds."""
    cfg = get_rule_config()
    model_label = "XGBoost" if cfg.get("active_model") == "xgboost" else "Random Forest"
    st.caption(
        f"Active model: **{model_label}** · "
        f"High amount > **₹{float(cfg['high_amount_threshold']):,.0f}** · "
        f"Velocity > **{int(cfg['max_tx_per_minute'])}/min** · "
        f"ML weight: **{int(round(float(cfg['ml_weight']) * 100))}%**"
    )
