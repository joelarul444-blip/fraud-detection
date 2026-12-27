"""Main Streamlit entry point for the AI-Based Real-Time Financial Fraud Detection System."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_RULE_CONFIG
from database import (
    clear_all_transactions,
    get_rule_config,
    init_db,
    update_rule_config,
)
from prediction import models_ready
from simulator import get_simulator, seed_initial_transactions

st.set_page_config(
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# One-time database initialization & gentle demo seed
init_db()
if "app_seeded" not in st.session_state:
    if models_ready():
        seed_initial_transactions(target_count=32)
    st.session_state.app_seeded = True

if "last_notified_alert_pk" not in st.session_state:
    st.session_state.last_notified_alert_pk = 0

if "auto_refresh_enabled" not in st.session_state:
    st.session_state.auto_refresh_enabled = True

if "refresh_interval_sec" not in st.session_state:
    st.session_state.refresh_interval_sec = 2

# Define multipage navigation (using app_pages/ per Streamlit 1.68 best practices)
pages = [
    st.Page(
        "app_pages/dashboard.py",
        title="Dashboard",
        icon=":material/dashboard:",
        help=(
            "Live overview of processed transactions, fraud detection rate, "
            "risk distribution charts, recent feed, and real-time high-risk alerts."
        ),
        default=True,
    ),
    st.Page(
        "app_pages/simulator.py",
        title="Transaction simulator",
        icon=":material/science:",
        help=(
            "Submit manual simulated transactions for instant scoring and control "
            "the background live transaction generator (start, pause, stop)."
        ),
    ),
    st.Page(
        "app_pages/alerts.py",
        title="Fraud alerts",
        icon=":material/warning:",
        help=(
            "Review suspicious and high-risk flagged transactions, inspect detection "
            "reasons, and record Approve or Block decisions."
        ),
    ),
    st.Page(
        "app_pages/history.py",
        title="Transaction history",
        icon=":material/receipt_long:",
        help=(
            "Search and filter all stored transactions, inspect full rule and ML "
            "breakdowns in a detail drawer, and export records as CSV."
        ),
    ),
    st.Page(
        "app_pages/model_performance.py",
        title="Model performance",
        icon=":material/insights:",
        help=(
            "Compare Random Forest and XGBoost on real held-out test metrics: "
            "accuracy, precision, recall, F1, confusion matrices, ROC and PR curves."
        ),
    ),
]

page = st.navigation(pages, position="sidebar")

# Shared sidebar controls for live stream & configurable rules
simulator = get_simulator()
sim_status = simulator.status()

with st.sidebar:
    st.markdown("### FraudShield AI")
    st.caption("Hybrid ML + rule-based monitor")

    if sim_status["state"] == "running":
        st.badge("Live stream active", icon=":material/bolt:", color="green")
    elif sim_status["state"] == "paused":
        st.badge("Live stream paused", icon=":material/pause:", color="orange")
    else:
        st.badge("Stream idle", icon=":material/stop:", color="gray")

    # Quick live simulation controls accessible from every page
    with st.container(border=True):
        st.markdown("**Live generator**")
        interval = st.slider(
            "Interval (sec)",
            min_value=1.0,
            max_value=10.0,
            value=float(sim_status["interval_seconds"]),
            step=0.5,
            key="sidebar_sim_interval",
        )
        scenario = st.selectbox(
            "Traffic scenario",
            ["Mixed (Realistic)", "Mostly Normal", "High Fraud Burst"],
            index=["Mixed (Realistic)", "Mostly Normal", "High Fraud Burst"].index(
                sim_status["scenario"]
                if sim_status["scenario"] in ["Mixed (Realistic)", "Mostly Normal", "High Fraud Burst"]
                else "Mixed (Realistic)"
            ),
            key="sidebar_sim_scenario",
        )
        simulator.configure(interval_seconds=interval, scenario=scenario)

        c1, c2, c3 = st.columns(3, gap="small")
        with c1:
            if st.button(
                "Start",
                icon=":material/play_arrow:",
                type="primary" if sim_status["state"] != "running" else "secondary",
                width="stretch",
                key="sb_sim_start",
            ):
                simulator.start(interval_seconds=interval, scenario=scenario)
                st.rerun()
        with c2:
            if st.button(
                "Pause",
                icon=":material/pause:",
                disabled=sim_status["state"] != "running",
                width="stretch",
                key="sb_sim_pause",
            ):
                simulator.pause()
                st.rerun()
        with c3:
            if st.button(
                "Stop",
                icon=":material/stop:",
                disabled=sim_status["state"] == "stopped",
                width="stretch",
                key="sb_sim_stop",
            ):
                simulator.stop()
                st.rerun()

        st.caption(
            f"Generated this session: **{sim_status['generated_count']}** · "
            f"High risk: **{sim_status['high_risk_count']}**"
        )

    # Configurable detection thresholds popover
    current_cfg = get_rule_config()
    with st.popover("Rule & model settings", icon=":material/tune:", width="stretch"):
        st.caption("Adjust hybrid detection thresholds stored in SQLite.")
        active_model_choice = st.segmented_control(
            "Active ML model",
            options=["xgboost", "random_forest"],
            format_func=lambda k: "XGBoost" if k == "xgboost" else "Random Forest",
            default=current_cfg.get("active_model", "xgboost"),
            required=True,
            key="cfg_active_model",
        )
        high_amt = st.number_input(
            "High amount threshold (₹)",
            min_value=5000.0,
            max_value=500000.0,
            value=float(current_cfg.get("high_amount_threshold", 50000.0)),
            step=5000.0,
            key="cfg_high_amount",
        )
        max_freq = st.number_input(
            "Max transactions / min",
            min_value=1,
            max_value=20,
            value=int(current_cfg.get("max_tx_per_minute", 3)),
            step=1,
            key="cfg_max_freq",
        )
        max_recent = st.number_input(
            "Suspicious tx limit (window)",
            min_value=1,
            max_value=10,
            value=int(current_cfg.get("max_recent_suspicious", 2)),
            step=1,
            key="cfg_max_recent",
        )
        night_amt = st.number_input(
            "Late-night amount limit (₹)",
            min_value=2000.0,
            max_value=200000.0,
            value=float(current_cfg.get("night_amount_threshold", 20000.0)),
            step=2000.0,
            key="cfg_night_amount",
        )
        ml_weight = st.slider(
            "ML weight in risk score",
            min_value=0.20,
            max_value=0.90,
            value=float(current_cfg.get("ml_weight", 0.60)),
            step=0.05,
            help="Remaining weight is assigned to rule-based signals.",
            key="cfg_ml_weight",
        )
        if st.button("Save thresholds", type="primary", width="stretch", key="cfg_save"):
            update_rule_config(
                {
                    "active_model": active_model_choice,
                    "high_amount_threshold": float(high_amt),
                    "max_tx_per_minute": int(max_freq),
                    "max_recent_suspicious": int(max_recent),
                    "night_amount_threshold": float(night_amt),
                    "ml_weight": float(ml_weight),
                }
            )
            st.toast("Detection thresholds updated.", icon=":material/check_circle:")
            st.rerun()

        if st.button("Reset to defaults", type="tertiary", width="stretch", key="cfg_reset"):
            update_rule_config(DEFAULT_RULE_CONFIG)
            st.toast("Thresholds reset to default values.", icon=":material/restart_alt:")
            st.rerun()

    st.toggle(
        "Auto-sync dashboard",
        key="auto_refresh_enabled",
        help="Automatically refresh live dashboard stats and feed without reloading the browser.",
    )
    if st.session_state.auto_refresh_enabled:
        st.selectbox(
            "Sync interval (sec)",
            options=[2, 3, 5, 10],
            key="refresh_interval_sec",
        )

    if st.button(
        "Clear stored data",
        icon=":material/delete_outline:",
        type="tertiary",
        width="stretch",
        key="sb_clear_data",
        help="Delete all stored simulated transactions, alerts, and audit actions.",
    ):
        clear_all_transactions()
        st.session_state.last_notified_alert_pk = 0
        st.toast("Cleared stored transaction records.", icon=":material/check_circle:")
        st.rerun()

    st.caption(
        ":material/science: Demo data is synthetically generated and clearly tagged as simulated."
    )

# Shared page title
with st.container(horizontal=True, vertical_alignment="center"):
    st.title(page.title, icon=page.icon, anchor=False)

page.run()
