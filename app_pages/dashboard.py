"""Live Fraud Monitoring Dashboard page."""

from __future__ import annotations

import streamlit as st

from database import (
    get_alerts,
    get_category_risk_stats,
    get_latest_high_risk_alert,
    get_recent_trend,
    get_risk_distribution,
    get_summary_stats,
    get_transactions,
    record_admin_action,
)
from simulator import get_simulator
from utils.charts import (
    render_category_risk_chart,
    render_risk_donut,
    render_risk_trend_chart,
)
from utils.ui_helpers import (
    build_transaction_display_df,
    card_header,
    ensure_models_or_stop,
    format_inr,
    render_rule_config_summary_caption,
)

st.caption(
    "Real-time monitoring powered by hybrid ML and configurable rules. "
    "All demo feed transactions are synthetically simulated."
)
render_rule_config_summary_caption()

if not ensure_models_or_stop():
    st.stop()

refresh_every = (
    f"{int(st.session_state.get('refresh_interval_sec', 2))}s"
    if st.session_state.get("auto_refresh_enabled", True)
    else None
)


@st.fragment(run_every=refresh_every)
def render_live_dashboard() -> None:
    sim_status = get_simulator().status()
    stats = get_summary_stats()
    latest_high = get_latest_high_risk_alert()

    # Real-time notification when a new High Risk transaction enters SQLite
    if latest_high is not None:
        alert_pk = int(latest_high["alert_pk"])
        if alert_pk > int(st.session_state.get("last_notified_alert_pk", 0)):
            if st.session_state.get("last_notified_alert_pk", 0) > 0:
                st.toast(
                    f"High risk alert: {latest_high['transaction_id']} "
                    f"({format_inr(latest_high['amount'])}) · {latest_high['risk_score']}%",
                    icon=":material/error:",
                )
            st.session_state.last_notified_alert_pk = alert_pk

    # Status bar
    with st.container(horizontal=True, vertical_alignment="center"):
        if sim_status["state"] == "running":
            st.badge(
                f"Live monitoring · {sim_status['interval_seconds']:.1f}s generator",
                icon=":material/bolt:",
                color="green",
            )
        elif sim_status["state"] == "paused":
            st.badge("Generator paused", icon=":material/pause:", color="orange")
        else:
            st.badge("Ready · manual or scheduled stream", icon=":material/shield:", color="gray")

        if stats["open_high_alerts"] > 0:
            st.badge(
                f"{stats['open_high_alerts']} open high-risk alerts",
                icon=":material/error:",
                color="red",
            )

    if sim_status.get("last_error"):
        st.warning(
            f"Background generator reported: {sim_status['last_error']}",
            title="Simulator warning",
            icon=":material/warning:",
        )

    # Immediate highlighted alert banner for latest open high-risk transaction
    if latest_high is not None:
        with st.container(border=True):
            c_info, c_act = st.columns([4, 1.3], vertical_alignment="center")
            with c_info:
                st.error(
                    f"**{latest_high['transaction_id']}** · {latest_high['merchant_name']} "
                    f"({latest_high['location']}) · **{format_inr(latest_high['amount'])}** · "
                    f"Risk **{latest_high['risk_score']}%** — {latest_high['summary_reason']}",
                    title="Latest high-risk transaction detected",
                    icon=":material/gpp_bad:",
                )
            with c_act:
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    if st.button(
                        "Block",
                        type="primary",
                        width="stretch",
                        key=f"dash_block_{latest_high['transaction_id']}",
                    ):
                        record_admin_action(
                            latest_high["transaction_id"],
                            "Blocked",
                            "Blocked from dashboard live alert banner.",
                        )
                        st.toast(f"Blocked {latest_high['transaction_id']}", icon=":material/block:")
                        st.rerun()
                with b2:
                    if st.button(
                        "Approve",
                        width="stretch",
                        key=f"dash_approve_{latest_high['transaction_id']}",
                    ):
                        record_admin_action(
                            latest_high["transaction_id"],
                            "Approved",
                            "Approved from dashboard live alert banner.",
                        )
                        st.toast(f"Approved {latest_high['transaction_id']}", icon=":material/check_circle:")
                        st.rerun()

    # KPI row (equal-height cards)
    with st.grid(4, gap="medium"):
        st.metric(
            "Transactions processed",
            f"{stats['total']:,}",
            border=True,
            height="stretch",
            help="Total simulated and processed transactions stored in SQLite.",
        )
        st.metric(
            "High-risk detected",
            f"{stats['high_risk']:,}",
            border=True,
            height="stretch",
            help="Transactions scoring 71–100 (classified as Fraudulent).",
        )
        st.metric(
            "Normal transactions",
            f"{stats['normal']:,}",
            border=True,
            height="stretch",
            help="Transactions scoring 0–30 (classified as Low Risk / Normal).",
        )
        st.metric(
            "Flagged rate",
            f"{stats['fraud_detection_rate']:.1f}%",
            border=True,
            height="stretch",
            help="Share of transactions scoring Medium Risk or High Risk (31–100).",
        )

    # Secondary compact metrics strip
    with st.grid(4, gap="medium"):
        st.metric("Medium-risk (Suspicious)", f"{stats['medium_risk']:,}", border=True, height="stretch")
        st.metric("Open alerts", f"{stats['open_alerts']:,}", border=True, height="stretch")
        st.metric("Average risk score", f"{stats['avg_risk_score']:.1f} / 100", border=True, height="stretch")
        st.metric("High-risk exposure", format_inr(stats["flagged_amount"]), border=True, height="stretch")

    # Charts row
    col_trend, col_dist = st.columns([1.45, 1], gap="medium")
    with col_trend:
        with st.container(border=True):
            card_header("Live risk score trajectory", "Last 40 transactions with Medium (31) and High (71) thresholds")
            render_risk_trend_chart(get_recent_trend(limit=40), height=270, key="dash_risk_trend")

    with col_dist:
        with st.container(border=True):
            card_header("Risk distribution", "Share of Low, Medium, and High Risk classifications")
            render_risk_donut(get_risk_distribution(), height=270, key="dash_risk_donut")

    # Category chart + recent alerts preview
    col_cat, col_feed_alerts = st.columns([1.15, 1.35], gap="medium")
    with col_cat:
        with st.container(border=True):
            card_header("Risk by merchant category", "Stacked counts sorted by High Risk volume")
            render_category_risk_chart(get_category_risk_stats(), height=280, key="dash_cat_chart")

    with col_feed_alerts:
        with st.container(border=True):
            card_header("Open alert panel", "Most recent Medium and High Risk items awaiting review")
            alerts_df = get_alerts(status_filter="Open", limit=8)
            if alerts_df.empty:
                st.caption("No open alerts right now.")
            else:
                alert_view = alerts_df[
                    ["transaction_id", "merchant_name", "amount", "risk_score", "risk_level", "summary_reason"]
                ].copy()
                st.dataframe(
                    alert_view,
                    hide_index=True,
                    height=280,
                    column_config={
                        "transaction_id": st.column_config.TextColumn("ID", width="small"),
                        "merchant_name": st.column_config.TextColumn("Merchant", width="small"),
                        "amount": st.column_config.NumberColumn("Amount", format="₹%,.0f", width="small"),
                        "risk_score": st.column_config.ProgressColumn(
                            "Risk", min_value=0, max_value=100, format="%d%%", width="small"
                        ),
                        "risk_level": st.column_config.TextColumn("Tier", width="small"),
                        "summary_reason": st.column_config.TextColumn("Reason"),
                    },
                    alt="Open fraud alerts awaiting analyst review",
                )

    # Live transaction feed
    with st.container(border=True):
        card_header(
            "Live transaction feed",
            "Latest incoming simulated transactions updated automatically from SQLite",
        )
        tx_df = get_transactions(limit=20)
        if tx_df.empty:
            st.caption("No transactions processed yet. Use the sidebar Live generator or Transaction simulator.")
        else:
            display_df = build_transaction_display_df(tx_df)

            def _style_risk_row(row):
                if row["status_label"] == "Fraudulent":
                    return ["background-color: rgba(184, 74, 74, 0.12)"] * len(row)
                if row["status_label"] == "Suspicious":
                    return ["background-color: rgba(183, 121, 31, 0.08)"] * len(row)
                return [""] * len(row)

            st.dataframe(
                display_df[
                    [
                        "transaction_id",
                        "timestamp",
                        "merchant_name",
                        "location",
                        "amount",
                        "risk_score",
                        "status_label",
                        "admin_decision",
                        "origin",
                    ]
                ].style.apply(_style_risk_row, axis=1),
                hide_index=True,
                height=340,
                column_config={
                    "transaction_id": st.column_config.TextColumn("Transaction ID", width="small"),
                    "timestamp": st.column_config.TextColumn("Timestamp"),
                    "merchant_name": st.column_config.TextColumn("Merchant"),
                    "location": st.column_config.TextColumn("Location"),
                    "amount": st.column_config.NumberColumn("Amount", format="₹%,.0f"),
                    "risk_score": st.column_config.ProgressColumn(
                        "Risk score", min_value=0, max_value=100, format="%d%%"
                    ),
                    "status_label": st.column_config.TextColumn("Status"),
                    "admin_decision": st.column_config.TextColumn("Action"),
                    "origin": st.column_config.TextColumn("Data source"),
                },
                alt="Live incoming simulated transaction feed with risk scores and classifications",
            )


render_live_dashboard()
