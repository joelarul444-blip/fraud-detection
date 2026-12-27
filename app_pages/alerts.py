"""Fraud Alerts review queue with Approve / Block actions and audit log."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database import (
    get_admin_actions,
    get_alerts,
    get_transaction_by_id,
    record_admin_action,
)
from utils.ui_helpers import (
    card_header,
    format_inr,
    render_transaction_detail_dialog,
    risk_badge_md,
    status_badge_md,
)

st.caption(
    "Review flagged Medium and High Risk transactions, inspect explainable reasons, "
    "and record Approve or Block analyst decisions. All actions are audited in SQLite."
)

refresh_every = (
    f"{int(st.session_state.get('refresh_interval_sec', 2))}s"
    if st.session_state.get("auto_refresh_enabled", True)
    else None
)


@st.dialog("Transaction risk breakdown", width="large", position="right")
def show_alert_detail_drawer(tx_data: dict) -> None:
    render_transaction_detail_dialog(tx_data)


f1, f2 = st.columns([1.2, 1.2], gap="medium")
with f1:
    status_filter = st.segmented_control(
        "Alert status",
        options=["Open", "Blocked", "Approved", "All"],
        default="Open",
        required=True,
        key="alerts_status_filter",
    )
with f2:
    risk_filter = st.pills(
        "Risk severity",
        options=["High Risk", "Medium Risk"],
        default=["High Risk", "Medium Risk"],
        selection_mode="multi",
        key="alerts_risk_filter",
    )


@st.fragment(run_every=refresh_every)
def render_alerts_queue() -> None:
    selected_risks = list(risk_filter) if risk_filter else ["High Risk", "Medium Risk"]
    alerts_df = get_alerts(status_filter=status_filter, risk_levels=selected_risks, limit=120)

    open_high_count = 0
    open_med_count = 0
    if not alerts_df.empty:
        open_mask = alerts_df["alert_status"] == "Open"
        open_high_count = int((open_mask & (alerts_df["risk_level"] == "High Risk")).sum())
        open_med_count = int((open_mask & (alerts_df["risk_level"] == "Medium Risk")).sum())

    with st.grid(3, gap="medium"):
        st.metric("Matching alerts", f"{len(alerts_df):,}", border=True, height="stretch")
        st.metric("Open High Risk", f"{open_high_count:,}", border=True, height="stretch")
        st.metric("Open Medium Risk", f"{open_med_count:,}", border=True, height="stretch")

    if alerts_df.empty:
        st.info(
            "No alerts match the selected filters. Flagged transactions appear here automatically when detected.",
            title="Queue clear",
            icon=":material/check_circle:",
        )
    else:
        for _, row in alerts_df.head(25).iterrows():
            tx_id = str(row["transaction_id"])
            risk_level = str(row["risk_level"])
            risk_score = int(row["risk_score"])
            alert_status = str(row["alert_status"])

            with st.container(border=True):
                top_l, top_r = st.columns([3.5, 1.5], vertical_alignment="center")
                with top_l:
                    st.markdown(
                        f"**`{tx_id}`** · {row['merchant_name']} ({row['merchant_category']}) · "
                        f"**{format_inr(float(row['amount']))}** · {row['location']}"
                    )
                    st.markdown(
                        f"{risk_badge_md(risk_level)} &nbsp; {status_badge_md(str(row['status_label']))} &nbsp; "
                        f"Risk score: **{risk_score}/100** (ML {float(row['ml_probability']) * 100:.1f}% · "
                        f"Rules {float(row['rule_score']):.0f})"
                    )
                    st.caption(
                        f"{row['summary_reason']} · {row['timestamp']} · "
                        f"Decision: **{alert_status}** · Simulated data"
                    )
                with top_r:
                    btn_cols = st.columns(3, gap="small")
                    with btn_cols[0]:
                        if st.button(
                            "Details",
                            width="stretch",
                            key=f"alert_det_{tx_id}",
                        ):
                            full_tx = get_transaction_by_id(tx_id)
                            if full_tx:
                                show_alert_detail_drawer(full_tx)
                    with btn_cols[1]:
                        if st.button(
                            "Approve",
                            disabled=alert_status == "Approved",
                            width="stretch",
                            key=f"alert_app_{tx_id}",
                        ):
                            record_admin_action(tx_id, "Approved", "Approved from Fraud Alerts queue.")
                            st.toast(f"Approved {tx_id}", icon=":material/check_circle:")
                            st.rerun()
                    with btn_cols[2]:
                        if st.button(
                            "Block",
                            type="primary" if alert_status == "Open" and risk_level == "High Risk" else "secondary",
                            disabled=alert_status == "Blocked",
                            width="stretch",
                            key=f"alert_blk_{tx_id}",
                        ):
                            record_admin_action(tx_id, "Blocked", "Blocked from Fraud Alerts queue.")
                            st.toast(f"Blocked {tx_id}", icon=":material/block:")
                            st.rerun()


render_alerts_queue()

# Admin audit log inside a guarded expander so it only loads when opened
audit_exp = st.expander("Recent admin action audit log", icon=":material/history:", on_change="rerun")
if audit_exp.open:
    with audit_exp:
        audit_df = get_admin_actions(limit=50)
        if audit_df.empty:
            st.caption("No Approve or Block actions recorded yet.")
        else:
            st.dataframe(
                audit_df[
                    ["performed_at", "transaction_id", "action", "merchant_name", "amount", "risk_score", "analyst_note"]
                ],
                hide_index=True,
                column_config={
                    "performed_at": st.column_config.TextColumn("Timestamp"),
                    "transaction_id": st.column_config.TextColumn("Transaction ID"),
                    "action": st.column_config.TextColumn("Decision"),
                    "merchant_name": st.column_config.TextColumn("Merchant"),
                    "amount": st.column_config.NumberColumn("Amount", format="₹%,.0f"),
                    "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d%%"),
                    "analyst_note": st.column_config.TextColumn("Note"),
                },
                alt="Audit log of analyst approve and block actions",
            )
