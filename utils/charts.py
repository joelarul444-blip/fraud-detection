"""Consistent, muted Apache ECharts visualizations via native st.echarts_chart.

Follows Streamlit 1.68 guidelines:
- One charting library across all pages (st.echarts_chart)
- DataFrame sources in dataset.source wherever applicable
- Theme-aware restrained colors matching .streamlit/config.toml
- Concise, informative alt= text on every chart
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from config import PALETTE


def render_risk_donut(dist_df: pd.DataFrame, height: int = 270, key: str | None = None) -> None:
    """Render muted risk distribution donut chart."""
    total = int(dist_df["count"].sum()) if not dist_df.empty else 0
    if total == 0:
        st.caption("No transactions yet. Start the live simulator or submit a transaction.")
        return

    color_map = {
        "Low Risk": PALETTE["low"],
        "Medium Risk": PALETTE["medium"],
        "High Risk": PALETTE["high"],
    }
    pie_data = [
        {
            "name": str(row["label"]),
            "value": int(row["count"]),
            "itemStyle": {"color": color_map.get(str(row["risk_level"]), PALETTE["secondary"])},
        }
        for _, row in dist_df.iterrows()
    ]

    option: dict[str, Any] = {
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
        "legend": {"bottom": 0, "icon": "circle", "itemWidth": 10, "itemHeight": 10},
        "series": [
            {
                "name": "Risk tier",
                "type": "pie",
                "radius": ["52%", "74%"],
                "center": ["50%", "44%"],
                "avoidLabelOverlap": True,
                "label": {"show": True, "formatter": "{d}%", "fontSize": 12},
                "data": pie_data,
            }
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=(
            f"Risk tier distribution across {total} transactions: "
            + ", ".join(f"{r['risk_level']} {int(r['count'])}" for _, r in dist_df.iterrows())
        ),
    )


def render_risk_trend_chart(trend_df: pd.DataFrame, height: int = 270, key: str | None = None) -> None:
    """Render live risk score trajectory for the most recent transactions."""
    if trend_df.empty:
        st.caption("No transaction history yet to display trend.")
        return

    plot_df = trend_df[["short_id", "risk_score", "amount"]].copy()
    plot_df["short_id"] = plot_df["short_id"].astype(str)

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis"},
        "grid": {"top": 24, "right": 18, "bottom": 34, "left": 42},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "category", "axisLabel": {"fontSize": 11}},
        "yAxis": {"type": "value", "min": 0, "max": 100, "name": "Score"},
        "series": [
            {
                "type": "line",
                "name": "Risk score",
                "smooth": 0.25,
                "symbolSize": 5,
                "encode": {"x": "short_id", "y": "risk_score", "tooltip": ["risk_score", "amount"]},
                "itemStyle": {"color": PALETTE["primary"]},
                "lineStyle": {"width": 2, "color": PALETTE["primary"]},
                "areaStyle": {"opacity": 0.12, "color": PALETTE["primary"]},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "lineStyle": {"type": "dashed", "width": 1},
                    "data": [
                        {"yAxis": 70, "name": "High risk", "itemStyle": {"color": PALETTE["high"]}, "label": {"formatter": "High (71+)"}},
                        {"yAxis": 30, "name": "Medium risk", "itemStyle": {"color": PALETTE["medium"]}, "label": {"formatter": "Med (31+)"}},
                    ],
                },
            }
        ],
    }
    avg_score = float(plot_df["risk_score"].mean())
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=f"Recent {len(plot_df)} transactions risk score timeline, averaging {avg_score:.0f} out of 100",
    )


def render_category_risk_chart(cat_df: pd.DataFrame, height: int = 290, key: str | None = None) -> None:
    """Render stacked bar chart of flagged vs normal count by merchant category."""
    if cat_df.empty:
        st.caption("No category statistics yet.")
        return

    df = cat_df.copy()
    df["normal"] = (df["total"] - df["high_risk"] - df["medium_risk"]).clip(lower=0)
    plot_df = df[["category", "normal", "medium_risk", "high_risk"]].head(8)

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": 0, "icon": "roundRect", "itemWidth": 10, "itemHeight": 10},
        "grid": {"top": 14, "right": 16, "bottom": 42, "left": 122},
        "dataset": {"source": plot_df},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category", "inverse": True},
        "series": [
            {"type": "bar", "name": "High Risk", "stack": "s", "encode": {"x": "high_risk", "y": "category"}, "itemStyle": {"color": PALETTE["high"]}},
            {"type": "bar", "name": "Medium Risk", "stack": "s", "encode": {"x": "medium_risk", "y": "category"}, "itemStyle": {"color": PALETTE["medium"]}},
            {"type": "bar", "name": "Low Risk", "stack": "s", "encode": {"x": "normal", "y": "category"}, "itemStyle": {"color": PALETTE["low"]}},
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt="Transaction risk breakdown by merchant category, sorted by highest risk volume",
    )


def render_risk_gauge(risk_score: int, risk_level: str, height: int = 220, key: str | None = None) -> None:
    """Render a restrained semicircle gauge for a single transaction's risk score."""
    accent = (
        PALETTE["high"]
        if risk_level == "High Risk"
        else PALETTE["medium"]
        if risk_level == "Medium Risk"
        else PALETTE["low"]
    )
    option: dict[str, Any] = {
        "series": [
            {
                "type": "gauge",
                "startAngle": 180,
                "endAngle": 0,
                "min": 0,
                "max": 100,
                "radius": "95%",
                "center": ["50%", "68%"],
                "axisLine": {
                    "lineStyle": {
                        "width": 14,
                        "color": [
                            [0.30, PALETTE["low"]],
                            [0.70, PALETTE["medium"]],
                            [1.00, PALETTE["high"]],
                        ],
                        "opacity": 0.85,
                    }
                },
                "pointer": {"length": "58%", "width": 5, "itemStyle": {"color": accent}},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"distance": 18, "fontSize": 11},
                "detail": {
                    "valueAnimation": True,
                    "fontSize": 28,
                    "fontWeight": 600,
                    "offsetCenter": [0, "-12%"],
                    "formatter": "{value}",
                    "color": accent,
                },
                "title": {
                    "offsetCenter": [0, "18%"],
                    "fontSize": 13,
                },
                "data": [{"value": int(risk_score), "name": risk_level}],
            }
        ]
    }
    st.echarts_chart(
        option,
        height=height,
        key=key,
        alt=f"Hybrid risk score gauge showing {risk_score} out of 100, classified as {risk_level}",
    )


def render_model_comparison_bar(metrics_report: dict[str, Any], height: int = 290) -> None:
    """Compare Random Forest vs XGBoost across all key metrics."""
    rf = metrics_report["models"]["random_forest"]
    xgb = metrics_report["models"]["xgboost"]
    rows = [
        {"metric": "Accuracy", "Random Forest": rf["accuracy"], "XGBoost": xgb["accuracy"]},
        {"metric": "Precision", "Random Forest": rf["precision"], "XGBoost": xgb["precision"]},
        {"metric": "Recall", "Random Forest": rf["recall"], "XGBoost": xgb["recall"]},
        {"metric": "F1-score", "Random Forest": rf["f1_score"], "XGBoost": xgb["f1_score"]},
        {"metric": "ROC-AUC", "Random Forest": rf["roc_auc"], "XGBoost": xgb["roc_auc"]},
        {"metric": "PR-AUC", "Random Forest": rf["pr_auc"], "XGBoost": xgb["pr_auc"]},
    ]
    df = pd.DataFrame(rows)

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
        "legend": {"bottom": 0},
        "grid": {"top": 20, "right": 18, "bottom": 42, "left": 50},
        "dataset": {"source": df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1.0, "axisLabel": {"formatter": "percent"}},
        "series": [
            {"type": "bar", "name": "Random Forest", "barMaxWidth": 28, "itemStyle": {"color": PALETTE["secondary"]}},
            {"type": "bar", "name": "XGBoost", "barMaxWidth": 28, "itemStyle": {"color": PALETTE["primary"]}},
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        alt="Metric comparison between Random Forest and XGBoost on the held-out test set",
    )


def render_roc_curves(metrics_report: dict[str, Any], height: int = 290) -> None:
    """Plot overlaid ROC curves for Random Forest and XGBoost."""
    rf_curve = metrics_report["models"]["random_forest"]["roc_curve"]
    xgb_curve = metrics_report["models"]["xgboost"]["roc_curve"]
    rf_auc = metrics_report["models"]["random_forest"]["roc_auc"]
    xgb_auc = metrics_report["models"]["xgboost"]["roc_auc"]

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0},
        "grid": {"top": 20, "right": 18, "bottom": 42, "left": 48},
        "xAxis": {"type": "value", "name": "FPR", "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": "TPR", "min": 0, "max": 1},
        "series": [
            {
                "type": "line",
                "name": f"XGBoost (AUC {xgb_auc:.3f})",
                "showSymbol": False,
                "data": xgb_curve,
                "lineStyle": {"width": 2.2, "color": PALETTE["primary"]},
                "itemStyle": {"color": PALETTE["primary"]},
            },
            {
                "type": "line",
                "name": f"Random Forest (AUC {rf_auc:.3f})",
                "showSymbol": False,
                "data": rf_curve,
                "lineStyle": {"width": 2.0, "color": PALETTE["secondary"]},
                "itemStyle": {"color": PALETTE["secondary"]},
            },
            {
                "type": "line",
                "name": "Random baseline",
                "showSymbol": False,
                "data": [[0, 0], [1, 1]],
                "lineStyle": {"width": 1.2, "type": "dashed", "color": "#94A3B8"},
                "itemStyle": {"color": "#94A3B8"},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        alt=f"ROC curve comparing XGBoost AUC {xgb_auc:.3f} and Random Forest AUC {rf_auc:.3f}",
    )


def render_pr_curves(metrics_report: dict[str, Any], height: int = 290) -> None:
    """Plot overlaid Precision-Recall curves for Random Forest and XGBoost."""
    rf_curve = metrics_report["models"]["random_forest"]["pr_curve"]
    xgb_curve = metrics_report["models"]["xgboost"]["pr_curve"]
    rf_ap = metrics_report["models"]["random_forest"]["pr_auc"]
    xgb_ap = metrics_report["models"]["xgboost"]["pr_auc"]

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0},
        "grid": {"top": 20, "right": 18, "bottom": 42, "left": 48},
        "xAxis": {"type": "value", "name": "Recall", "min": 0, "max": 1},
        "yAxis": {"type": "value", "name": "Precision", "min": 0, "max": 1},
        "series": [
            {
                "type": "line",
                "name": f"XGBoost (AP {xgb_ap:.3f})",
                "showSymbol": False,
                "data": xgb_curve,
                "lineStyle": {"width": 2.2, "color": PALETTE["primary"]},
                "itemStyle": {"color": PALETTE["primary"]},
            },
            {
                "type": "line",
                "name": f"Random Forest (AP {rf_ap:.3f})",
                "showSymbol": False,
                "data": rf_curve,
                "lineStyle": {"width": 2.0, "color": PALETTE["secondary"]},
                "itemStyle": {"color": PALETTE["secondary"]},
            },
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        alt=f"Precision-Recall curve comparing XGBoost PR-AUC {xgb_ap:.3f} and Random Forest PR-AUC {rf_ap:.3f}",
    )


def render_confusion_matrix_heatmap(cm_dict: dict[str, int], model_title: str, height: int = 260) -> None:
    """Render a crisp 2x2 confusion matrix heatmap."""
    tn = int(cm_dict["tn"])
    fp = int(cm_dict["fp"])
    fn = int(cm_dict["fn"])
    tp = int(cm_dict["tp"])
    max_val = max(tn, fp, fn, tp, 1)

    option: dict[str, Any] = {
        "tooltip": {"position": "top"},
        "grid": {"top": 18, "right": 18, "bottom": 42, "left": 86},
        "xAxis": {"type": "category", "data": ["Pred Normal", "Pred Fraud"], "splitArea": {"show": True}},
        "yAxis": {"type": "category", "data": ["Actual Fraud", "Actual Normal"], "splitArea": {"show": True}},
        "visualMap": {
            "min": 0,
            "max": max_val,
            "show": False,
            "inRange": {"color": ["#E8EEF4", "#9FB3C8", "#486581", "#243B53"]},
        },
        "series": [
            {
                "name": model_title,
                "type": "heatmap",
                "data": [
                    [0, 1, tn],
                    [1, 1, fp],
                    [0, 0, fn],
                    [1, 0, tp],
                ],
                "label": {"show": True, "fontSize": 15, "fontWeight": 600},
            }
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        alt=f"{model_title} confusion matrix: TP {tp}, FN {fn}, FP {fp}, TN {tn}",
    )


def render_feature_importance_chart(top_features: list[dict[str, Any]], model_title: str, height: int = 330) -> None:
    """Render horizontal bar chart of top feature importances."""
    if not top_features:
        st.caption("No feature importance data available.")
        return

    df = pd.DataFrame(top_features[:12]).copy()
    df["feature"] = df["feature"].astype(str)

    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"top": 12, "right": 24, "bottom": 28, "left": 180},
        "dataset": {"source": df},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category", "inverse": True, "axisLabel": {"fontSize": 11}},
        "series": [
            {
                "type": "bar",
                "name": "Importance",
                "encode": {"x": "importance", "y": "feature"},
                "itemStyle": {"color": PALETTE["primary"]},
                "barMaxWidth": 18,
            }
        ],
    }
    top_name = str(df.iloc[0]["feature"])
    st.echarts_chart(
        option,
        height=height,
        alt=f"Top {len(df)} feature importances for {model_title}, led by {top_name}",
    )


def render_smote_balance_chart(smote_report: dict[str, Any], height: int = 230) -> None:
    """Show training class distribution before and after SMOTE resampling."""
    before = smote_report["before"]
    after = smote_report["after"]
    df = pd.DataFrame(
        [
            {"stage": "Before SMOTE", "Normal": int(before["normal"]), "Fraud": int(before["fraud"])},
            {"stage": "After SMOTE", "Normal": int(after["normal"]), "Fraud": int(after["fraud"])},
        ]
    )
    option: dict[str, Any] = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": 0},
        "grid": {"top": 18, "right": 18, "bottom": 42, "left": 60},
        "dataset": {"source": df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [
            {"type": "bar", "name": "Normal", "barMaxWidth": 38, "itemStyle": {"color": PALETTE["low"]}},
            {"type": "bar", "name": "Fraud", "barMaxWidth": 38, "itemStyle": {"color": PALETTE["high"]}},
        ],
    }
    st.echarts_chart(
        option,
        height=height,
        alt=f"Training set class counts before SMOTE ({before['fraud']} fraud) and after SMOTE ({after['fraud']} fraud)",
    )
