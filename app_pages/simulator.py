"""Transaction Simulator page — manual scoring + live background stream controls."""

from __future__ import annotations

from datetime import datetime, time

import pandas as pd
import streamlit as st

from config import (
    ALL_LOCATIONS,
    CHANNELS,
    DEVICE_TYPES,
    DOMESTIC_LOCATIONS,
    INTERNATIONAL_LOCATIONS,
    MERCHANTS_BY_CATEGORY,
    MERCHANT_CATEGORIES,
)
from database import get_rule_config
from prediction import predict_and_store_transaction
from simulator import generate_simulated_transaction, get_simulator
from utils.charts import render_risk_gauge
from utils.ui_helpers import (
    card_header,
    ensure_models_or_stop,
    format_inr,
    render_rule_config_summary_caption,
    risk_badge_md,
    status_badge_md,
)

st.caption(
    "Simulate individual financial transactions or control the live background generator. "
    "All generated events are clearly labeled as simulated data — no real banking integrations."
)
render_rule_config_summary_caption()

if not ensure_models_or_stop():
    st.stop()

if "sim_last_outcome" not in st.session_state:
    st.session_state.sim_last_outcome = None

tab_manual, tab_live = st.tabs(
    [":material/edit_note: Manual transaction check", ":material/bolt: Live stream generator"]
)

with tab_manual:
    left_col, right_col = st.columns([1.2, 1], gap="medium")

    with left_col:
        with st.container(border=True):
            card_header("Enter transaction details", "Scored instantly by both ML models and configurable rules")

            # Preset buttons for quick demonstration during viva/presentation
            p_cols = st.columns(3, gap="small")
            with p_cols[0]:
                if st.button("Normal preset", width="stretch", key="preset_normal"):
                    st.session_state.update(
                        {
                            "sim_amount": 1450.0,
                            "sim_category": "Groceries",
                            "sim_home": "Bengaluru, IN",
                            "sim_location": "Bengaluru, IN",
                            "sim_channel": "UPI",
                            "sim_device": "Mobile App",
                            "sim_tx_time": time(14, 30),
                            "sim_freq_1m": 1,
                            "sim_freq_1h": 2,
                            "sim_recent_flagged": 0,
                            "sim_new_device": False,
                        }
                    )
            with p_cols[1]:
                if st.button("Suspicious preset", width="stretch", key="preset_suspicious"):
                    st.session_state.update(
                        {
                            "sim_amount": 58000.0,
                            "sim_category": "Electronics",
                            "sim_home": "Mumbai, IN",
                            "sim_location": "Delhi NCR, IN",
                            "sim_channel": "Credit Card",
                            "sim_device": "Web Browser",
                            "sim_tx_time": time(23, 15),
                            "sim_freq_1m": 3,
                            "sim_freq_1h": 7,
                            "sim_recent_flagged": 1,
                            "sim_new_device": True,
                        }
                    )
            with p_cols[2]:
                if st.button("High-risk preset", width="stretch", key="preset_fraud"):
                    st.session_state.update(
                        {
                            "sim_amount": 165000.0,
                            "sim_category": "Crypto & Forex",
                            "sim_home": "Chennai, IN",
                            "sim_location": "Dubai, AE",
                            "sim_channel": "Credit Card",
                            "sim_device": "Web Browser",
                            "sim_tx_time": time(2, 10),
                            "sim_freq_1m": 6,
                            "sim_freq_1h": 18,
                            "sim_recent_flagged": 3,
                            "sim_new_device": True,
                        }
                    )

            with st.form("manual_tx_form", border=False):
                c1, c2 = st.columns(2, gap="small")
                with c1:
                    amount = st.number_input(
                        "Transaction amount (₹)",
                        min_value=1.0,
                        max_value=50_000_000.0,
                        value=float(st.session_state.get("sim_amount", 2500.0)),
                        step=500.0,
                        key="sim_amount",
                    )
                    category = st.selectbox(
                        "Merchant category",
                        options=MERCHANT_CATEGORIES,
                        index=MERCHANT_CATEGORIES.index(
                            st.session_state.get("sim_category", "Online Marketplace")
                        ),
                        key="sim_category",
                    )
                    merchant_options = MERCHANTS_BY_CATEGORY.get(category, ["Custom Merchant"])
                    merchant_name = st.text_input(
                        "Merchant name",
                        value=merchant_options[0],
                        placeholder="e.g., Amazon India",
                    )
                    channel = st.selectbox(
                        "Payment channel",
                        options=CHANNELS,
                        index=CHANNELS.index(st.session_state.get("sim_channel", "UPI")),
                        key="sim_channel",
                    )
                    device_type = st.selectbox(
                        "Device type",
                        options=DEVICE_TYPES,
                        index=DEVICE_TYPES.index(st.session_state.get("sim_device", "Mobile App")),
                        key="sim_device",
                    )

                with c2:
                    home_location = st.selectbox(
                        "Cardholder home location",
                        options=DOMESTIC_LOCATIONS,
                        index=DOMESTIC_LOCATIONS.index(
                            st.session_state.get("sim_home", "Mumbai, IN")
                        ),
                        key="sim_home",
                    )
                    location = st.selectbox(
                        "Transaction location",
                        options=ALL_LOCATIONS,
                        index=ALL_LOCATIONS.index(
                            st.session_state.get("sim_location", "Mumbai, IN")
                        ),
                        key="sim_location",
                    )
                    tx_time = st.time_input(
                        "Transaction time",
                        value=st.session_state.get("sim_tx_time", datetime.now().time()),
                        key="sim_tx_time",
                    )
                    tx_freq_1m = st.number_input(
                        "Transactions in last 1 minute",
                        min_value=1,
                        max_value=30,
                        value=int(st.session_state.get("sim_freq_1m", 1)),
                        step=1,
                        key="sim_freq_1m",
                    )
                    tx_freq_1h = st.number_input(
                        "Transactions in last 1 hour",
                        min_value=1,
                        max_value=100,
                        value=int(st.session_state.get("sim_freq_1h", 2)),
                        step=1,
                        key="sim_freq_1h",
                    )

                c3, c4 = st.columns(2, vertical_alignment="bottom")
                with c3:
                    recent_flagged = st.number_input(
                        "Recent suspicious tx count",
                        min_value=0,
                        max_value=20,
                        value=int(st.session_state.get("sim_recent_flagged", 0)),
                        step=1,
                        key="sim_recent_flagged",
                    )
                with c4:
                    is_new_device = st.checkbox(
                        "Unrecognized / new device",
                        value=bool(st.session_state.get("sim_new_device", False)),
                        key="sim_new_device",
                    )

                submitted = st.form_submit_button(
                    "Analyze transaction",
                    type="primary",
                    icon=":material/analytics:",
                    width="stretch",
                )

            if submitted:
                try:
                    now = datetime.now()
                    tx_dt = now.replace(hour=tx_time.hour, minute=tx_time.minute, second=now.second)
                    payload = {
                        "timestamp": tx_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "amount": float(amount),
                        "merchant_name": merchant_name.strip() or merchant_options[0],
                        "merchant_category": category,
                        "location": location,
                        "home_location": home_location,
                        "channel": channel,
                        "device_type": device_type,
                        "tx_freq_1m": int(tx_freq_1m),
                        "tx_freq_1h": int(max(tx_freq_1h, tx_freq_1m)),
                        "recent_flagged_count": int(recent_flagged),
                        "is_international": int(location in INTERNATIONAL_LOCATIONS),
                        "is_unusual_location": int(
                            location in INTERNATIONAL_LOCATIONS or location != home_location
                        ),
                        "is_new_device": int(is_new_device),
                        "hour_of_day": int(tx_time.hour),
                        "day_of_week": int(tx_dt.weekday()),
                        "is_simulated": True,
                        "source": "manual_sim",
                    }
                    outcome = predict_and_store_transaction(payload, rule_config=get_rule_config())
                    st.session_state.sim_last_outcome = outcome
                    risk_lvl = outcome["prediction"]["risk_level"]
                    if risk_lvl == "High Risk":
                        st.toast(
                            f"High risk detected ({outcome['prediction']['risk_score']}%)",
                            icon=":material/error:",
                        )
                    else:
                        st.toast(
                            f"Transaction stored as {risk_lvl}",
                            icon=":material/check_circle:",
                        )
                except ValueError as exc:
                    st.error(str(exc), title="Invalid transaction input", icon=":material/error:")
                except Exception as exc:
                    st.error(
                        f"Prediction failed: {exc}",
                        title="Inference error",
                        icon=":material/error:",
                    )

    with right_col:
        with st.container(border=True):
            card_header("Instant risk assessment", "Explainable hybrid result saved to SQLite")
            outcome = st.session_state.sim_last_outcome
            if outcome is None:
                st.caption("Submit a transaction on the left to view the risk score, model probabilities, and triggered rules.")
            else:
                tx = outcome["transaction"]
                pred = outcome["prediction"]
                db_info = outcome["db"]

                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"`{tx['transaction_id']}`")
                    st.markdown(f"{risk_badge_md(pred['risk_level'])} &nbsp; {status_badge_md(pred['status_label'])}")

                render_risk_gauge(pred["risk_score"], pred["risk_level"], height=210, key="sim_gauge")

                if pred["risk_level"] == "High Risk":
                    st.error(
                        f"{pred['summary_reason']} (Alert recorded: `{db_info['alert_id']}`)",
                        title="Immediate fraud alert raised",
                        icon=":material/gpp_bad:",
                    )
                elif pred["risk_level"] == "Medium Risk":
                    st.warning(
                        f"{pred['summary_reason']} (Alert recorded: `{db_info['alert_id']}`)",
                        title="Suspicious activity flagged for review",
                        icon=":material/warning:",
                    )
                else:
                    st.success(
                        pred["summary_reason"],
                        title="Transaction cleared as low risk",
                        icon=":material/verified_user:",
                    )

                with st.grid(3, gap="small"):
                    st.metric("XGBoost prob", f"{pred['xgb_probability'] * 100:.1f}%", border=True, height="stretch")
                    st.metric("Random Forest", f"{pred['rf_probability'] * 100:.1f}%", border=True, height="stretch")
                    st.metric("Rule score", f"{pred['rule_score']:.0f} / 100", border=True, height="stretch")

                st.caption(
                    f"Score breakdown: ML contributes **{pred['ml_component']}** pts "
                    f"({int(pred['ml_weight'] * 100)}%) + Rules contribute **{pred['rule_component']}** pts "
                    f"({int(pred['rule_weight'] * 100)}%)."
                )

                st.markdown("**Explanation**")
                for reason in pred["reasons"]:
                    st.markdown(f"- {reason}")

                if pred["triggered_rules"]:
                    st.dataframe(
                        pd.DataFrame(pred["triggered_rules"])[["code", "name", "severity", "weight"]],
                        hide_index=True,
                        column_config={
                            "code": st.column_config.TextColumn("Code", width="small"),
                            "name": st.column_config.TextColumn("Rule"),
                            "severity": st.column_config.TextColumn("Severity", width="small"),
                            "weight": st.column_config.NumberColumn("Weight", format="+%d"),
                        },
                        alt="Triggered rule signals for the simulated transaction",
                    )

with tab_live:
    simulator = get_simulator()

    @st.fragment(run_every="2s")
    def render_live_generator_panel() -> None:
        status = simulator.status()
        with st.container(border=True):
            card_header(
                "Background live transaction stream",
                "Continuously generates clearly labeled simulated transactions on a background thread",
            )

            c_stat, c_cnt, c_hi = st.columns(3, gap="small")
            with c_stat:
                st.metric("Generator state", status["state"].title(), border=True, height="stretch")
            with c_cnt:
                st.metric("Simulated count", f"{status['generated_count']:,}", border=True, height="stretch")
            with c_hi:
                st.metric("High-risk generated", f"{status['high_risk_count']:,}", border=True, height="stretch")

            ctrl_col1, ctrl_col2 = st.columns(2, gap="medium")
            with ctrl_col1:
                interval = st.slider(
                    "Generation interval (seconds)",
                    min_value=1.0,
                    max_value=10.0,
                    value=float(status["interval_seconds"]),
                    step=0.5,
                    key="page_sim_interval",
                )
            with ctrl_col2:
                scenario = st.segmented_control(
                    "Scenario mix",
                    options=["Mostly Normal", "Mixed (Realistic)", "High Fraud Burst"],
                    default=status["scenario"]
                    if status["scenario"] in ["Mostly Normal", "Mixed (Realistic)", "High Fraud Burst"]
                    else "Mixed (Realistic)",
                    required=True,
                    key="page_sim_scenario",
                )
            simulator.configure(interval_seconds=interval, scenario=scenario)

            b1, b2, b3, b4 = st.columns(4, gap="small")
            with b1:
                if st.button(
                    "Start stream",
                    icon=":material/play_arrow:",
                    type="primary",
                    width="stretch",
                    key="page_sim_start",
                ):
                    simulator.start(interval_seconds=interval, scenario=scenario)
                    st.rerun()
            with b2:
                if st.button(
                    "Pause",
                    icon=":material/pause:",
                    disabled=status["state"] != "running",
                    width="stretch",
                    key="page_sim_pause",
                ):
                    simulator.pause()
                    st.rerun()
            with b3:
                if st.button(
                    "Stop",
                    icon=":material/stop:",
                    disabled=status["state"] == "stopped",
                    width="stretch",
                    key="page_sim_stop",
                ):
                    simulator.stop()
                    st.rerun()
            with b4:
                if st.button(
                    "Inject 5 now",
                    icon=":material/bolt:",
                    width="stretch",
                    key="page_sim_burst",
                ):
                    for _ in range(5):
                        tx_sim = generate_simulated_transaction(scenario=scenario, source="live_sim")
                        predict_and_store_transaction(tx_sim)
                    st.toast("Injected 5 simulated transactions.", icon=":material/check_circle:")
                    st.rerun()

            if status["last_tx"]:
                lt = status["last_tx"]
                st.caption(
                    f"Latest generated: `{lt['transaction_id']}` · {lt['merchant_name']} "
                    f"({lt['location']}) · {format_inr(lt['amount'])} · "
                    f"Risk **{lt['risk_score']}%** ({lt['status_label']}) · Simulated"
                )
            if status["last_error"]:
                st.warning(status["last_error"], title="Stream error", icon=":material/warning:")

    render_live_generator_panel()
