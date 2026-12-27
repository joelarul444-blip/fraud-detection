"""Central configuration, paths, and domain catalogs for the Fraud Detection System."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Project directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"

DATASET_PATH: Path = DATA_DIR / "synthetic_transactions.csv"
DB_PATH: Path = DATA_DIR / "fraud_detection.db"

RF_MODEL_PATH: Path = MODELS_DIR / "random_forest.joblib"
XGB_MODEL_PATH: Path = MODELS_DIR / "xgboost.joblib"
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"

# Ensure required folders exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Default configurable fraud rule thresholds
DEFAULT_RULE_CONFIG: dict[str, Any] = {
    "high_amount_threshold": 50000.0,     # ₹50,000
    "max_tx_per_minute": 3,               # > 3 transactions in 1 min
    "max_recent_suspicious": 2,           # >= 2 suspicious tx in recent window
    "night_amount_threshold": 20000.0,    # Late-night high-value anomaly (₹20,000)
    "ml_weight": 0.60,                    # Weight of ML probability vs rules in 0-100 score
    "active_model": "xgboost",            # "xgboost" or "random_forest"
    "low_risk_max": 30,                   # 0-30 Low Risk
    "medium_risk_max": 70,                # 31-70 Medium Risk, 71-100 High Risk
}

# Domain catalogs (realistic Indian fintech merchants & locations)
MERCHANT_CATEGORIES: list[str] = [
    "Groceries",
    "Dining & Food",
    "Fuel & Transport",
    "Utilities & Bills",
    "Healthcare",
    "Retail & Apparel",
    "Electronics",
    "Online Marketplace",
    "Travel & Flights",
    "Crypto & Forex",
    "Luxury & Jewelry",
    "Wire Transfer",
]

MERCHANTS_BY_CATEGORY: dict[str, list[str]] = {
    "Groceries": ["BigBasket", "DMart Ready", "Blinkit", "Reliance Fresh", "Zepto"],
    "Dining & Food": ["Swiggy", "Zomato", "Starbucks India", "Barbeque Nation", "Domino's"],
    "Fuel & Transport": ["IndianOil", "HPCL Station", "Uber India", "Ola Cabs", "Metro Rail"],
    "Utilities & Bills": ["BESCOM", "Airtel Postpaid", "Jio Fiber", "Tata Power", "ACT Broadband"],
    "Healthcare": ["Apollo Pharmacy", "1mg Health", "Manipal Hospital", "PharmEasy", "Practo"],
    "Retail & Apparel": ["Myntra", "Ajio", "Zara India", "Westside", "Decathlon"],
    "Electronics": ["Croma", "Reliance Digital", "Apple Store India", "Vijay Sales", "Imagine"],
    "Online Marketplace": ["Amazon India", "Flipkart", "Meesho", "Snapdeal", "Nykaa"],
    "Travel & Flights": ["MakeMyTrip", "IndiGo Airlines", "IRCTC", "Air India", "Cleartrip"],
    "Crypto & Forex": ["GlobalFX Exchange", "CoinPulse OTC", "CrossBorder Pay", "NovaCrypto"],
    "Luxury & Jewelry": ["Tanishq", "Kalyan Jewellers", "CaratLane", "Luxe Boutique", "Ethos Watches"],
    "Wire Transfer": ["RapidWire Remit", "SwiftTransfer Desk", "DirectFund NEFT", "P2P Instant"],
}

DOMESTIC_LOCATIONS: list[str] = [
    "Mumbai, IN",
    "Bengaluru, IN",
    "Delhi NCR, IN",
    "Chennai, IN",
    "Hyderabad, IN",
    "Pune, IN",
    "Kolkata, IN",
    "Ahmedabad, IN",
    "Jaipur, IN",
    "Kochi, IN",
]

INTERNATIONAL_LOCATIONS: list[str] = [
    "Dubai, AE",
    "Singapore, SG",
    "London, UK",
    "Lagos, NG",
    "Moscow, RU",
    "New York, US",
    "Bangkok, TH",
    "Kuala Lumpur, MY",
]

ALL_LOCATIONS: list[str] = DOMESTIC_LOCATIONS + INTERNATIONAL_LOCATIONS

CHANNELS: list[str] = ["UPI", "Credit Card", "Debit Card", "Net Banking", "Digital Wallet"]
DEVICE_TYPES: list[str] = ["Mobile App", "Web Browser", "POS Terminal", "ATM"]

# Muted, calm semantic colors (matching .streamlit/config.toml)
PALETTE = {
    "low": "#2E7D5B",
    "medium": "#B7791F",
    "high": "#B84A4A",
    "primary": "#334E68",
    "secondary": "#64748B",
    "info": "#3E6B89",
}

RISK_LABELS = {
    "Low Risk": "Normal",
    "Medium Risk": "Suspicious",
    "High Risk": "Fraudulent",
}
