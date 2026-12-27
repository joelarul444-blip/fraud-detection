"""Dataset generation, cleaning, feature engineering, scaling, and SMOTE balancing.

Supports a realistic synthetic Indian financial transactions dataset (in INR).
All learned statistics (category medians, one-hot columns, StandardScaler) are fit
strictly on training data to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    CHANNELS,
    DATASET_PATH,
    DEVICE_TYPES,
    DOMESTIC_LOCATIONS,
    INTERNATIONAL_LOCATIONS,
    MERCHANTS_BY_CATEGORY,
    MERCHANT_CATEGORIES,
    PREPROCESSOR_PATH,
)

# Typical transaction amount medians (INR) per category for normal activity
_NORMAL_CATEGORY_AMOUNT_PARAMS: dict[str, tuple[float, float]] = {
    "Groceries": (7.1, 0.70),          # ~₹1,200 median
    "Dining & Food": (6.6, 0.65),      # ~₹735
    "Fuel & Transport": (6.8, 0.60),   # ~₹900
    "Utilities & Bills": (7.5, 0.65),  # ~₹1,800
    "Healthcare": (7.4, 0.80),         # ~₹1,635
    "Retail & Apparel": (7.9, 0.75),   # ~₹2,700
    "Electronics": (9.7, 0.85),        # ~₹16,300
    "Online Marketplace": (7.8, 0.85), # ~₹2,440
    "Travel & Flights": (9.2, 0.75),   # ~₹9,900
    "Crypto & Forex": (9.9, 0.90),     # ~₹19,900
    "Luxury & Jewelry": (10.3, 0.70),  # ~₹29,700
    "Wire Transfer": (9.5, 0.95),      # ~₹13,360
}

NUMERIC_FEATURES: list[str] = [
    "amount",
    "log_amount",
    "amount_to_cat_ratio",
    "tx_freq_1m",
    "tx_freq_1h",
    "velocity_ratio",
    "recent_flagged_count",
    "is_international",
    "is_new_device",
    "is_unusual_location",
    "is_night",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "risk_context_score",
    "high_amount_flag",
]

CATEGORICAL_FEATURES: list[str] = ["merchant_category", "channel", "device_type"]


@dataclass
class PreprocessorArtifact:
    """Serializable preprocessing state fit strictly on training data."""

    scaler: StandardScaler
    category_medians: dict[str, float]
    global_amount_median: float
    feature_columns: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    high_amount_threshold: float = 50000.0


def generate_synthetic_dataset(
    n_samples: int = 25000,
    fraud_ratio: float = 0.032,
    random_state: int = 42,
    save_path: Path | None = DATASET_PATH,
) -> pd.DataFrame:
    """Generate a realistic, imbalanced synthetic financial transaction dataset.

    Intentionally includes overlapping edge cases (e.g., legitimate high-value
    travel/electronics purchases, legitimate international trips, and stealthy
    low-value card-testing fraud) so ML evaluation reflects real-world trade-offs.
    """
    rng = np.random.default_rng(random_state)
    n_fraud = int(round(n_samples * fraud_ratio))
    n_normal = n_samples - n_fraud

    base_time = datetime(2026, 10, 1, 0, 0, 0)
    normal_cat_probs = np.array([
        0.16, 0.15, 0.12, 0.11, 0.07, 0.10, 0.06, 0.12, 0.05, 0.015, 0.02, 0.025
    ])
    normal_cat_probs /= normal_cat_probs.sum()

    fraud_cat_probs = np.array([
        0.03, 0.03, 0.02, 0.02, 0.02, 0.06, 0.14, 0.11, 0.10, 0.18, 0.13, 0.16
    ])
    fraud_cat_probs /= fraud_cat_probs.sum()

    # Hour distributions: normal peaks during day; fraud skews late-night but overlaps
    normal_hour_probs = np.array([
        0.01, 0.008, 0.006, 0.005, 0.008, 0.015, 0.03, 0.045, 0.055, 0.065,
        0.07, 0.07, 0.07, 0.065, 0.06, 0.06, 0.065, 0.07, 0.07, 0.06,
        0.045, 0.03, 0.018, 0.013,
    ])
    normal_hour_probs /= normal_hour_probs.sum()

    fraud_hour_probs = np.array([
        0.08, 0.09, 0.09, 0.075, 0.055, 0.035, 0.025, 0.025, 0.025, 0.025,
        0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.035, 0.035,
        0.04, 0.045, 0.05, 0.065,
    ])
    fraud_hour_probs /= fraud_hour_probs.sum()

    rows: list[dict[str, Any]] = []

    def _build_rows(count: int, is_fraud: int) -> None:
        cat_probs = fraud_cat_probs if is_fraud else normal_cat_probs
        hour_probs = fraud_hour_probs if is_fraud else normal_hour_probs
        chan_probs = (
            [0.24, 0.34, 0.14, 0.20, 0.08] if is_fraud else [0.42, 0.22, 0.16, 0.10, 0.10]
        )
        dev_probs = (
            [0.32, 0.50, 0.10, 0.08] if is_fraud else [0.58, 0.22, 0.15, 0.05]
        )

        categories = rng.choice(MERCHANT_CATEGORIES, size=count, p=cat_probs)
        channels = rng.choice(CHANNELS, size=count, p=chan_probs)
        devices = rng.choice(DEVICE_TYPES, size=count, p=dev_probs)
        home_locs = rng.choice(DOMESTIC_LOCATIONS, size=count)
        hours = rng.choice(np.arange(24), size=count, p=hour_probs)
        day_offsets = rng.integers(0, 75, size=count)
        minutes = rng.integers(0, 60, size=count)
        seconds = rng.integers(0, 60, size=count)

        for i in range(count):
            cat = str(categories[i])
            home = str(home_locs[i])
            merchant = str(rng.choice(MERCHANTS_BY_CATEGORY[cat]))
            ts = base_time + timedelta(
                days=int(day_offsets[i]),
                hours=int(hours[i]),
                minutes=int(minutes[i]),
                seconds=int(seconds[i]),
            )

            mu, sigma = _NORMAL_CATEGORY_AMOUNT_PARAMS[cat]
            if not is_fraud:
                amount = float(np.clip(rng.lognormal(mu, sigma), 50.0, 280000.0))
                # Small realistic tail of big legitimate purchases (e.g. flights, electronics, jewelry)
                if rng.random() < 0.032:
                    amount = float(rng.uniform(52000.0, 185000.0))
                is_intl = int(rng.random() < 0.035)
                if is_intl:
                    location = str(rng.choice(INTERNATIONAL_LOCATIONS))
                    is_unusual_loc = 1
                else:
                    is_unusual_loc = int(rng.random() < 0.065)
                    if is_unusual_loc:
                        choices = [loc for loc in DOMESTIC_LOCATIONS if loc != home]
                        location = str(rng.choice(choices))
                    else:
                        location = home
                is_new_device = int(rng.random() < 0.09)
                tx_freq_1m = int(rng.choice([1, 2, 3, 4, 5], p=[0.74, 0.17, 0.055, 0.025, 0.01]))
                tx_freq_1h = int(max(tx_freq_1m, rng.poisson(3.2) + 1))
                recent_flagged = int(rng.choice([0, 1, 2], p=[0.91, 0.075, 0.015]))
            else:
                # Multiple realistic fraud archetypes
                archetype = rng.choice(
                    ["high_value_takeover", "velocity_burst", "stealth_testing", "cross_border"],
                    p=[0.35, 0.25, 0.15, 0.25],
                )
                if archetype == "high_value_takeover":
                    amount = float(rng.uniform(42000.0, 260000.0))
                    is_intl = int(rng.random() < 0.25)
                    is_unusual_loc = int(rng.random() < 0.72)
                    is_new_device = int(rng.random() < 0.72)
                    tx_freq_1m = int(rng.choice([1, 2, 3, 4, 5], p=[0.20, 0.25, 0.25, 0.18, 0.12]))
                    tx_freq_1h = int(max(tx_freq_1m, rng.poisson(7.0) + 2))
                    recent_flagged = int(rng.choice([0, 1, 2, 3], p=[0.22, 0.30, 0.30, 0.18]))
                elif archetype == "velocity_burst":
                    amount = float(rng.uniform(3500.0, 88000.0))
                    is_intl = int(rng.random() < 0.18)
                    is_unusual_loc = int(rng.random() < 0.48)
                    is_new_device = int(rng.random() < 0.45)
                    tx_freq_1m = int(rng.choice([3, 4, 5, 6, 7], p=[0.18, 0.32, 0.24, 0.16, 0.10]))
                    tx_freq_1h = int(max(tx_freq_1m, rng.poisson(12.0) + 4))
                    recent_flagged = int(rng.choice([0, 1, 2, 3, 4], p=[0.12, 0.24, 0.32, 0.20, 0.12]))
                elif archetype == "cross_border":
                    amount = float(rng.uniform(18000.0, 195000.0))
                    is_intl = int(rng.random() < 0.85)
                    is_unusual_loc = 1 if is_intl else int(rng.random() < 0.75)
                    is_new_device = int(rng.random() < 0.58)
                    tx_freq_1m = int(rng.choice([1, 2, 3, 4], p=[0.32, 0.32, 0.22, 0.14]))
                    tx_freq_1h = int(max(tx_freq_1m, rng.poisson(6.0) + 2))
                    recent_flagged = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.30, 0.26, 0.14]))
                else:
                    # Stealth card testing — harder to separate cleanly
                    amount = float(rng.uniform(450.0, 18500.0))
                    is_intl = int(rng.random() < 0.22)
                    is_unusual_loc = int(rng.random() < 0.42)
                    is_new_device = int(rng.random() < 0.52)
                    tx_freq_1m = int(rng.choice([2, 3, 4, 5], p=[0.30, 0.32, 0.24, 0.14]))
                    tx_freq_1h = int(max(tx_freq_1m, rng.poisson(8.0) + 2))
                    recent_flagged = int(rng.choice([0, 1, 2], p=[0.42, 0.34, 0.24]))

                if is_intl:
                    location = str(rng.choice(INTERNATIONAL_LOCATIONS))
                elif is_unusual_loc:
                    choices = [loc for loc in DOMESTIC_LOCATIONS if loc != home]
                    location = str(rng.choice(choices))
                else:
                    location = home

            rows.append(
                {
                    "transaction_id": "",
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "amount": round(amount, 2),
                    "merchant_category": cat,
                    "merchant_name": merchant,
                    "location": location,
                    "home_location": home,
                    "channel": str(channels[i]),
                    "device_type": str(devices[i]),
                    "tx_freq_1m": tx_freq_1m,
                    "tx_freq_1h": tx_freq_1h,
                    "recent_flagged_count": recent_flagged,
                    "is_international": is_intl,
                    "is_new_device": is_new_device,
                    "is_unusual_location": is_unusual_loc,
                    "hour_of_day": int(ts.hour),
                    "day_of_week": int(ts.weekday()),
                    "is_fraud": is_fraud,
                }
            )

    _build_rows(n_normal, 0)
    _build_rows(n_fraud, 1)

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df["transaction_id"] = [f"TXN-{100001 + idx}" for idx in range(len(df))]

    # Introduce a tiny realistic fraction of missing values & duplicates to validate cleaning
    miss_idx_amt = rng.choice(df.index, size=max(5, int(0.002 * len(df))), replace=False)
    miss_idx_dev = rng.choice(df.index, size=max(5, int(0.002 * len(df))), replace=False)
    df.loc[miss_idx_amt, "amount"] = np.nan
    df.loc[miss_idx_dev, "device_type"] = np.nan

    dup_rows = df.sample(n=min(15, max(2, len(df) // 1000)), random_state=random_state)
    df = pd.concat([df, dup_rows], ignore_index=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def load_dataset(path: Path = DATASET_PATH, generate_if_missing: bool = True) -> pd.DataFrame:
    """Load the transaction CSV, generating a synthetic dataset if absent."""
    if not path.exists():
        if not generate_if_missing:
            raise FileNotFoundError(f"Dataset not found at {path}")
        return generate_synthetic_dataset(save_path=path)
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove duplicate records and impute missing values cleanly."""
    initial_rows = len(df)
    cleaned = df.copy()

    # Drop exact duplicates and duplicate transaction IDs if present
    cleaned = cleaned.drop_duplicates()
    if "transaction_id" in cleaned.columns:
        non_empty = cleaned["transaction_id"].astype(str).str.len() > 0
        if non_empty.any():
            cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first")
    duplicates_removed = initial_rows - len(cleaned)

    # Count and impute missing values
    missing_before = int(cleaned.isna().sum().sum())
    numeric_cols = [
        "amount",
        "tx_freq_1m",
        "tx_freq_1h",
        "recent_flagged_count",
        "is_international",
        "is_new_device",
        "is_unusual_location",
        "hour_of_day",
        "day_of_week",
    ]
    for col in numeric_cols:
        if col in cleaned.columns and cleaned[col].isna().any():
            median_val = float(cleaned[col].median()) if not cleaned[col].dropna().empty else 0.0
            cleaned[col] = cleaned[col].fillna(median_val)

    cat_cols = ["merchant_category", "merchant_name", "location", "home_location", "channel", "device_type"]
    for col in cat_cols:
        if col in cleaned.columns and cleaned[col].isna().any():
            mode_series = cleaned[col].mode()
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)

    # Clamp impossible negative amounts
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
    cleaned["tx_freq_1m"] = pd.to_numeric(cleaned["tx_freq_1m"], errors="coerce").fillna(1).clip(lower=0)
    cleaned["tx_freq_1h"] = pd.to_numeric(cleaned["tx_freq_1h"], errors="coerce").fillna(1).clip(lower=0)
    cleaned["recent_flagged_count"] = (
        pd.to_numeric(cleaned["recent_flagged_count"], errors="coerce").fillna(0).clip(lower=0)
    )

    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_imputed": missing_before,
        "final_rows": len(cleaned),
    }
    return cleaned.reset_index(drop=True), report


def engineer_features(
    df: pd.DataFrame,
    category_medians: dict[str, float],
    global_amount_median: float,
    high_amount_threshold: float = 50000.0,
) -> pd.DataFrame:
    """Create domain-specific features for amount, frequency, time, and location risk."""
    out = df.copy()

    # Derive time fields if timestamp provided and hour/day missing
    if "timestamp" in out.columns and ("hour_of_day" not in out.columns or "day_of_week" not in out.columns):
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        out["hour_of_day"] = ts.dt.hour.fillna(12).astype(int)
        out["day_of_week"] = ts.dt.weekday.fillna(0).astype(int)

    amount = out["amount"].astype(float).clip(lower=0.0)
    out["log_amount"] = np.log1p(amount)

    cat_med = out["merchant_category"].map(category_medians).fillna(global_amount_median).clip(lower=1.0)
    out["amount_to_cat_ratio"] = (amount / cat_med).clip(lower=0.0, upper=50.0)

    hour = out["hour_of_day"].astype(float) % 24.0
    out["is_night"] = hour.isin([0, 1, 2, 3, 4, 5, 23]).astype(int)
    out["is_weekend"] = (out["day_of_week"].astype(int) >= 5).astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    freq_1m = out["tx_freq_1m"].astype(float).clip(lower=0.0)
    freq_1h = out["tx_freq_1h"].astype(float).clip(lower=freq_1m)
    expected_per_min = (freq_1h / 60.0).clip(lower=0.25)
    out["velocity_ratio"] = (freq_1m / expected_per_min).clip(lower=0.0, upper=40.0)

    out["is_international"] = out["is_international"].astype(int)
    out["is_new_device"] = out["is_new_device"].astype(int)
    out["is_unusual_location"] = out["is_unusual_location"].astype(int)
    out["risk_context_score"] = (
        out["is_unusual_location"] + out["is_international"] + out["is_new_device"]
    )
    out["high_amount_flag"] = (amount > high_amount_threshold).astype(int)

    return out


def prepare_training_splits(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.15,
    random_state: int = 42,
    use_smote: bool = True,
) -> dict[str, Any]:
    """Clean, split (train/val/test), fit preprocessor on train only, and apply SMOTE to train.

    Returns scaled arrays, original test dataframe metadata, preprocessor artifact,
    and summary counts for transparent reporting.
    """
    cleaned, cleaning_report = clean_dataset(df)
    y = cleaned["is_fraud"].astype(int)

    # First hold out stratified test set
    train_val_idx, test_idx = train_test_split(
        cleaned.index, test_size=test_size, stratify=y, random_state=random_state
    )
    # Split remaining into train and validation for threshold tuning
    rel_val_size = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=rel_val_size,
        stratify=y.loc[train_val_idx],
        random_state=random_state,
    )

    train_raw = cleaned.loc[train_idx].reset_index(drop=True)
    val_raw = cleaned.loc[val_idx].reset_index(drop=True)
    test_raw = cleaned.loc[test_idx].reset_index(drop=True)

    y_train = train_raw["is_fraud"].astype(int).to_numpy()
    y_val = val_raw["is_fraud"].astype(int).to_numpy()
    y_test = test_raw["is_fraud"].astype(int).to_numpy()

    # Fit category amount medians strictly on training data
    global_median = float(train_raw["amount"].median())
    cat_medians = {
        str(k): float(v)
        for k, v in train_raw.groupby("merchant_category")["amount"].median().to_dict().items()
    }

    def _featurize(frame: pd.DataFrame) -> pd.DataFrame:
        eng = engineer_features(frame, cat_medians, global_median)
        subset = eng[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        return pd.get_dummies(subset, columns=CATEGORICAL_FEATURES, dtype=float)

    X_train_df = _featurize(train_raw)
    feature_columns = list(X_train_df.columns)

    X_val_df = _featurize(val_raw).reindex(columns=feature_columns, fill_value=0.0)
    X_test_df = _featurize(test_raw).reindex(columns=feature_columns, fill_value=0.0)

    # Fit StandardScaler strictly on numeric features of training set
    scaler = StandardScaler()
    X_train_df = X_train_df.copy()
    X_val_df = X_val_df.copy()
    X_test_df = X_test_df.copy()

    X_train_df[NUMERIC_FEATURES] = scaler.fit_transform(X_train_df[NUMERIC_FEATURES])
    X_val_df[NUMERIC_FEATURES] = scaler.transform(X_val_df[NUMERIC_FEATURES])
    X_test_df[NUMERIC_FEATURES] = scaler.transform(X_test_df[NUMERIC_FEATURES])

    X_train_np = X_train_df.to_numpy(dtype=np.float32)
    X_val_np = X_val_df.to_numpy(dtype=np.float32)
    X_test_np = X_test_df.to_numpy(dtype=np.float32)

    pre_smote_counts = {
        "normal": int((y_train == 0).sum()),
        "fraud": int((y_train == 1).sum()),
    }

    if use_smote:
        smote = SMOTE(sampling_strategy=0.35, random_state=random_state, k_neighbors=5)
        X_train_res, y_train_res = smote.fit_resample(X_train_np, y_train)
    else:
        X_train_res, y_train_res = X_train_np, y_train

    post_smote_counts = {
        "normal": int((y_train_res == 0).sum()),
        "fraud": int((y_train_res == 1).sum()),
    }

    artifact = PreprocessorArtifact(
        scaler=scaler,
        category_medians=cat_medians,
        global_amount_median=global_median,
        feature_columns=feature_columns,
        numeric_features=list(NUMERIC_FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
    )

    return {
        "X_train": X_train_res,
        "y_train": y_train_res,
        "X_val": X_val_np,
        "y_val": y_val,
        "X_test": X_test_np,
        "y_test": y_test,
        "test_raw": test_raw,
        "artifact": artifact,
        "cleaning_report": cleaning_report,
        "smote_report": {
            "enabled": use_smote,
            "before": pre_smote_counts,
            "after": post_smote_counts,
            "sampling_strategy": 0.35 if use_smote else None,
        },
        "split_sizes": {
            "train_original": len(train_raw),
            "train_after_smote": int(len(y_train_res)),
            "validation": len(val_raw),
            "test": len(test_raw),
            "total_fraud_rate": round(float(y.mean()), 5),
        },
    }


def transform_single_transaction(
    tx: dict[str, Any],
    artifact: PreprocessorArtifact,
) -> np.ndarray:
    """Transform one validated transaction dictionary into the scaled model feature vector."""
    row = pd.DataFrame([tx])

    # Guarantee required columns with safe defaults
    defaults: dict[str, Any] = {
        "amount": 0.0,
        "merchant_category": "Online Marketplace",
        "channel": "UPI",
        "device_type": "Mobile App",
        "tx_freq_1m": 1,
        "tx_freq_1h": 1,
        "recent_flagged_count": 0,
        "is_international": 0,
        "is_new_device": 0,
        "is_unusual_location": 0,
        "hour_of_day": 12,
        "day_of_week": 0,
    }
    for key, val in defaults.items():
        if key not in row.columns or pd.isna(row.loc[0, key]):
            row[key] = val

    eng = engineer_features(
        row,
        category_medians=artifact.category_medians,
        global_amount_median=artifact.global_amount_median,
        high_amount_threshold=artifact.high_amount_threshold,
    )
    subset = eng[artifact.numeric_features + artifact.categorical_features]
    encoded = pd.get_dummies(subset, columns=artifact.categorical_features, dtype=float)
    aligned = encoded.reindex(columns=artifact.feature_columns, fill_value=0.0).copy()
    aligned[artifact.numeric_features] = artifact.scaler.transform(aligned[artifact.numeric_features])
    return aligned.to_numpy(dtype=np.float32)


def save_preprocessor(artifact: PreprocessorArtifact, path: Path = PREPROCESSOR_PATH) -> None:
    """Persist preprocessor artifact with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)


def load_preprocessor(path: Path = PREPROCESSOR_PATH) -> PreprocessorArtifact:
    """Load persisted preprocessor artifact."""
    return joblib.load(path)


if __name__ == "__main__":
    df_gen = generate_synthetic_dataset(save_path=DATASET_PATH)
    cleaned_df, report = clean_dataset(df_gen)
    print(f"Generated dataset: {DATASET_PATH} ({len(df_gen)} raw rows)")
    print(f"Cleaning report: {report}")
    print(f"Fraud rate: {cleaned_df['is_fraud'].mean():.2%}")
