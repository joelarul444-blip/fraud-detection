"""Model training, threshold tuning, evaluation, and serialization pipeline.

Trains both Random Forest and XGBoost classifiers on SMOTE-balanced training data,
tunes recall-prioritizing decision thresholds on the validation split, evaluates
on the untouched test set, and saves models plus real computed metrics.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from config import (
    DATASET_PATH,
    METRICS_PATH,
    PREPROCESSOR_PATH,
    RF_MODEL_PATH,
    XGB_MODEL_PATH,
)
from preprocessing import (
    load_dataset,
    prepare_training_splits,
    save_preprocessor,
)


def _find_recall_priority_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.60,
    target_recall: float = 0.86,
) -> float:
    """Pick a decision threshold on validation data prioritizing fraud recall.

    Selects the threshold maximizing F1 among candidates meeting ``min_precision``,
    falling back to the threshold achieving ``target_recall`` if feasible.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5

    p = precisions[:-1]
    r = recalls[:-1]
    f1s = np.where((p + r) > 0, 2.0 * p * r / (p + r), 0.0)

    # First try candidates meeting both reasonable precision and strong recall
    both_mask = (p >= min_precision) & (r >= target_recall)
    if both_mask.any():
        idx = int(np.argmax(np.where(both_mask, f1s, -1.0)))
        return float(np.clip(thresholds[idx], 0.15, 0.85))

    # Next maximize F1 among candidates meeting minimum precision
    prec_mask = p >= min_precision
    if prec_mask.any():
        idx = int(np.argmax(np.where(prec_mask, f1s, -1.0)))
        return float(np.clip(thresholds[idx], 0.15, 0.85))

    # Fallback: overall best F1
    idx = int(np.argmax(f1s))
    return float(np.clip(thresholds[idx], 0.15, 0.85))


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 180) -> list[list[float]]:
    """Downsample ROC/PR curve coordinates evenly for lightweight JSON storage."""
    if len(x) <= max_points:
        idxs = np.arange(len(x))
    else:
        idxs = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [[round(float(x[i]), 4), round(float(y[i]), 4)] for i in idxs]


def _evaluate_model(
    name: str,
    model: Any,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    """Evaluate a trained classifier on validation-tuned threshold and untouched test set."""
    val_probs = model.predict_proba(X_val)[:, 1]
    threshold = _find_recall_priority_threshold(y_val, val_probs)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    fpr, tpr, _ = roc_curve(y_test, test_probs)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, test_probs)

    importances = getattr(model, "feature_importances_", np.zeros(len(feature_names)))
    order = np.argsort(importances)[::-1][:15]
    top_features = [
        {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
        for i in order
    ]

    return {
        "name": name,
        "decision_threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": _downsample_curve(fpr, tpr),
        "pr_curve": _downsample_curve(pr_rec, pr_prec),
        "top_features": top_features,
    }


def train_and_evaluate(random_state: int = 42, use_smote: bool = True) -> dict[str, Any]:
    """Run full end-to-end training pipeline and persist models + evaluation report."""
    print("Loading dataset...")
    raw_df = load_dataset(DATASET_PATH, generate_if_missing=True)

    print("Cleaning, engineering features, splitting, scaling, and applying SMOTE to train...")
    splits = prepare_training_splits(raw_df, random_state=random_state, use_smote=use_smote)

    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    artifact = splits["artifact"]

    # 1. Random Forest Classifier
    print("Training Random Forest classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=14,
        min_samples_split=6,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # 2. XGBoost Classifier
    print("Training XGBoost classifier...")
    neg = int((y_train == 0).sum())
    pos = max(1, int((y_train == 1).sum()))
    xgb_model = XGBClassifier(
        n_estimators=260,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.5,
        scale_pos_weight=float(np.sqrt(neg / pos)),
        eval_metric="aucpr",
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    print("Evaluating models on held-out test set...")
    rf_metrics = _evaluate_model(
        "Random Forest", rf_model, X_val, y_val, X_test, y_test, artifact.feature_columns
    )
    xgb_metrics = _evaluate_model(
        "XGBoost", xgb_model, X_val, y_val, X_test, y_test, artifact.feature_columns
    )

    # Recommend model with higher PR-AUC (tie-break by F1)
    if (xgb_metrics["pr_auc"], xgb_metrics["f1_score"]) >= (rf_metrics["pr_auc"], rf_metrics["f1_score"]):
        recommended = "xgboost"
    else:
        recommended = "random_forest"

    # Save artifacts
    joblib.dump(rf_model, RF_MODEL_PATH)
    joblib.dump(xgb_model, XGB_MODEL_PATH)
    save_preprocessor(artifact, PREPROCESSOR_PATH)

    report: dict[str, Any] = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": str(DATASET_PATH.name),
        "cleaning_report": splits["cleaning_report"],
        "split_sizes": splits["split_sizes"],
        "smote_report": splits["smote_report"],
        "n_features": len(artifact.feature_columns),
        "feature_columns": artifact.feature_columns,
        "recommended_model": recommended,
        "models": {
            "random_forest": rf_metrics,
            "xgboost": xgb_metrics,
        },
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Training Summary ===")
    for key in ("random_forest", "xgboost"):
        m = report["models"][key]
        print(
            f"{m['name']:14s} | Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} | "
            f"Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | "
            f"ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
            f"Thr: {m['decision_threshold']:.3f}"
        )
    print(f"Recommended model: {recommended}")
    print(f"Saved metrics to: {METRICS_PATH}")
    return report


if __name__ == "__main__":
    train_and_evaluate()
