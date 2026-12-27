"""Model Performance page — real held-out metrics comparing Random Forest and XGBoost."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.charts import (
    render_confusion_matrix_heatmap,
    render_feature_importance_chart,
    render_model_comparison_bar,
    render_pr_curves,
    render_roc_curves,
    render_smote_balance_chart,
)
from utils.ui_helpers import (
    card_header,
    ensure_models_or_stop,
    get_cached_metrics,
)

st.caption(
    "Real evaluation results computed on the untouched stratified test split. "
    "No hardcoded or fabricated metrics."
)

if not ensure_models_or_stop():
    st.stop()

report = get_cached_metrics()
if not report:
    st.error("Metrics report could not be loaded.", icon=":material/error:")
    st.stop()

rf = report["models"]["random_forest"]
xgb = report["models"]["xgboost"]
recommended_key = report.get("recommended_model", "xgboost")
recommended_name = "XGBoost" if recommended_key == "xgboost" else "Random Forest"

selected_model_key = st.segmented_control(
    "Inspect model",
    options=["xgboost", "random_forest"],
    format_func=lambda k: "XGBoost" if k == "xgboost" else "Random Forest",
    default=recommended_key,
    required=True,
    key="perf_model_select",
)
active = xgb if selected_model_key == "xgboost" else rf

st.caption(
    f"Last trained: **{report['trained_at']}** · "
    f"Recommended by PR-AUC: **{recommended_name}** · "
    f"Features: **{report['n_features']}** · "
    f"Test split: **{report['split_sizes']['test']:,}** rows · "
    f"Fraud rate: **{report['split_sizes']['total_fraud_rate']:.2%}**"
)

# Selected model headline metrics
with st.grid(6, gap="small"):
    st.metric("Accuracy", f"{active['accuracy']:.2%}", border=True, height="stretch")
    st.metric("Precision", f"{active['precision']:.2%}", border=True, height="stretch")
    st.metric("Recall", f"{active['recall']:.2%}", border=True, height="stretch")
    st.metric("F1-score", f"{active['f1_score']:.2%}", border=True, height="stretch")
    st.metric("ROC-AUC", f"{active['roc_auc']:.4f}", border=True, height="stretch")
    st.metric("PR-AUC", f"{active['pr_auc']:.4f}", border=True, height="stretch")

# Comparison summary table + grouped bar chart
c_comp_chart, c_comp_table = st.columns([1.35, 1], gap="medium")
with c_comp_chart:
    with st.container(border=True):
        card_header("Random Forest vs XGBoost", "Side-by-side held-out test metrics")
        render_model_comparison_bar(report, height=290)

with c_comp_table:
    with st.container(border=True):
        card_header("Metric table", "Recall-prioritized thresholds tuned on validation split")
        comp_df = pd.DataFrame(
            [
                {"Metric": "Accuracy", "Random Forest": rf["accuracy"], "XGBoost": xgb["accuracy"]},
                {"Metric": "Precision", "Random Forest": rf["precision"], "XGBoost": xgb["precision"]},
                {"Metric": "Recall", "Random Forest": rf["recall"], "XGBoost": xgb["recall"]},
                {"Metric": "F1-score", "Random Forest": rf["f1_score"], "XGBoost": xgb["f1_score"]},
                {"Metric": "ROC-AUC", "Random Forest": rf["roc_auc"], "XGBoost": xgb["roc_auc"]},
                {"Metric": "PR-AUC", "Random Forest": rf["pr_auc"], "XGBoost": xgb["pr_auc"]},
                {"Metric": "Decision threshold", "Random Forest": rf["decision_threshold"], "XGBoost": xgb["decision_threshold"]},
            ]
        )
        st.dataframe(
            comp_df,
            hide_index=True,
            height=290,
            column_config={
                "Metric": st.column_config.TextColumn("Metric"),
                "Random Forest": st.column_config.NumberColumn("Random Forest", format="%.4f"),
                "XGBoost": st.column_config.NumberColumn("XGBoost", format="%.4f"),
            },
            alt="Comparison table of Random Forest and XGBoost evaluation metrics",
        )

# ROC & PR curves
c_roc, c_pr = st.columns(2, gap="medium")
with c_roc:
    with st.container(border=True):
        card_header("ROC curve", "True positive rate vs false positive rate")
        render_roc_curves(report, height=290)

with c_pr:
    with st.container(border=True):
        card_header("Precision-Recall curve", "Primary curve for imbalanced fraud detection")
        render_pr_curves(report, height=290)

# Confusion matrices side by side
c_cm_rf, c_cm_xgb = st.columns(2, gap="medium")
with c_cm_rf:
    with st.container(border=True):
        card_header(
            "Random Forest confusion matrix",
            f"Threshold {rf['decision_threshold']:.3f} · "
            f"TP {rf['confusion_matrix']['tp']} · FN {rf['confusion_matrix']['fn']} · "
            f"FP {rf['confusion_matrix']['fp']} · TN {rf['confusion_matrix']['tn']}",
        )
        render_confusion_matrix_heatmap(rf["confusion_matrix"], "Random Forest", height=250)

with c_cm_xgb:
    with st.container(border=True):
        card_header(
            "XGBoost confusion matrix",
            f"Threshold {xgb['decision_threshold']:.3f} · "
            f"TP {xgb['confusion_matrix']['tp']} · FN {xgb['confusion_matrix']['fn']} · "
            f"FP {xgb['confusion_matrix']['fp']} · TN {xgb['confusion_matrix']['tn']}",
        )
        render_confusion_matrix_heatmap(xgb["confusion_matrix"], "XGBoost", height=250)

# Feature importance + SMOTE resampling summary
c_feat, c_smote = st.columns([1.35, 1], gap="medium")
with c_feat:
    with st.container(border=True):
        card_header(
            f"Top feature importances ({active['name']})",
            "Engineered and encoded signals driving model predictions",
        )
        render_feature_importance_chart(active["top_features"], active["name"], height=330)

with c_smote:
    with st.container(border=True):
        card_header(
            "Dataset cleaning & SMOTE",
            "Resampling applied strictly to training split to prevent data leakage",
        )
        render_smote_balance_chart(report["smote_report"], height=220)
        clean = report["cleaning_report"]
        splits = report["split_sizes"]
        st.table(
            {
                "Raw rows": f"{clean['initial_rows']:,}",
                "Duplicates removed": f"{clean['duplicates_removed']:,}",
                "Missing values imputed": f"{clean['missing_values_imputed']:,}",
                "Train (original → SMOTE)": f"{splits['train_original']:,} → {splits['train_after_smote']:,}",
                "Validation / Test": f"{splits['validation']:,} / {splits['test']:,}",
            },
            border="horizontal",
            width="stretch",
            alt="Dataset cleaning and train-validation-test split statistics",
        )
