"""Transaction History page with search, filters, detail drawer, and CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database import get_transaction_by_id, get_transactions
from utils.ui_helpers import (
    build_transaction_display_df,
    card_header,
    render_transaction_detail_dialog,
)

st.caption(
    "Search and filter all processed transactions stored in SQLite. "
    "Use the Details action on any row to inspect its ML probability, triggered rules, and audit trail."
)


@st.dialog("Transaction details", width="large", position="right")
def open_tx_drawer(tx_data: dict) -> None:
    render_transaction_detail_dialog(tx_data)


# Filter toolbar
with st.container(border=True):
    f1, f2, f3 = st.columns([1.8, 1.2, 1.2], vertical_alignment="bottom", gap="small")
    with f1:
        search_query = st.text_input(
            "Search transactions",
            placeholder="Transaction ID, merchant, category, or city...",
            key="hist_search",
        )
    with f2:
        risk_levels = st.pills(
            "Risk tiers",
            options=["Low Risk", "Medium Risk", "High Risk"],
            default=["Low Risk", "Medium Risk", "High Risk"],
            selection_mode="multi",
            key="hist_risk_levels",
        )
    with f3:
        decision_opts = st.multiselect(
            "Admin decision",
            options=["Auto-Cleared", "Pending", "Approved", "Blocked"],
            default=[],
            placeholder="All decisions",
            key="hist_decisions",
        )

    s1, s2 = st.columns([1.5, 1], vertical_alignment="bottom")
    with s1:
        source_opts = st.pills(
            "Data source",
            options=["live_sim", "manual_sim", "seed"],
            format_func=lambda s: {
                "live_sim": "Live simulator",
                "manual_sim": "Manual check",
                "seed": "Seeded demo",
            }.get(s, s),
            selection_mode="multi",
            key="hist_sources",
        )
    with s2:
        row_limit = st.selectbox(
            "Max rows",
            options=[100, 250, 500, 1000],
            index=1,
            key="hist_limit",
        )

df_raw = get_transactions(
    limit=int(row_limit),
    search=search_query,
    risk_levels=list(risk_levels) if risk_levels else None,
    decisions=list(decision_opts) if decision_opts else None,
    sources=list(source_opts) if source_opts else None,
)

if df_raw.empty:
    st.info(
        "No transactions match the current filters.",
        title="No matching records",
        icon=":material/search:",
    )
    st.stop()

display_df = build_transaction_display_df(df_raw)
display_df["inspect"] = ":material/visibility: View"

with st.container(border=True):
    h_left, h_right = st.columns([3, 1], vertical_alignment="center")
    with h_left:
        card_header(
            f"Showing {len(display_df):,} transactions",
            "Click View on any row to open the full explainability breakdown",
        )
    with h_right:
        csv_bytes = display_df.drop(columns=["inspect"]).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export CSV",
            data=csv_bytes,
            file_name="fraud_detection_history.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.dataframe(
        display_df[
            [
                "inspect",
                "transaction_id",
                "timestamp",
                "merchant_name",
                "merchant_category",
                "amount",
                "location",
                "risk_score",
                "risk_level",
                "ml_prob_pct",
                "rule_score",
                "admin_decision",
                "origin",
            ]
        ],
        hide_index=True,
        height=460,
        key="history_table",
        column_config={
            "inspect": st.column_config.ButtonColumn(
                "Details",
                key="hist_row_inspect",
                width="small",
                type="tertiary",
            ),
            "transaction_id": st.column_config.TextColumn("Transaction ID", pinned=True),
            "timestamp": st.column_config.TextColumn("Timestamp"),
            "merchant_name": st.column_config.TextColumn("Merchant"),
            "merchant_category": st.column_config.TextColumn("Category"),
            "amount": st.column_config.NumberColumn("Amount", format="₹%,.0f"),
            "location": st.column_config.TextColumn("Location"),
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", min_value=0, max_value=100, format="%d%%"
            ),
            "risk_level": st.column_config.TextColumn("Risk tier"),
            "ml_prob_pct": st.column_config.NumberColumn("ML prob", format="%.1f%%"),
            "rule_score": st.column_config.NumberColumn("Rule score", format="%.0f"),
            "admin_decision": st.column_config.TextColumn("Decision"),
            "origin": st.column_config.TextColumn("Source"),
        },
        alt="Filtered transaction history table with risk scores, decisions, and view actions",
    )

# Open detail drawer only on the click rerun
click_state = st.session_state.get("hist_row_inspect")
if click_state is not None:
    row_idx = int(click_state["row"])
    if 0 <= row_idx < len(display_df):
        clicked_tx_id = str(display_df.iloc[row_idx]["transaction_id"])
        full_tx = get_transaction_by_id(clicked_tx_id)
        if full_tx:
            open_tx_drawer(full_tx)
