"""Background live transaction generator and starter data seeder.

Generates realistic simulated banking transactions (clearly tagged as simulated)
on a background daemon thread with Start / Pause / Stop controls and configurable
generation intervals.
"""

from __future__ import annotations

import random
import threading
import uuid
from datetime import datetime, timedelta
from typing import Any

from config import (
    CHANNELS,
    DEVICE_TYPES,
    DOMESTIC_LOCATIONS,
    INTERNATIONAL_LOCATIONS,
    MERCHANTS_BY_CATEGORY,
    MERCHANT_CATEGORIES,
)
from database import count_transactions, get_recent_velocity_metrics
from prediction import models_ready, predict_and_store_transaction


def generate_simulated_transaction(
    scenario: str = "Mixed (Realistic)",
    source: str = "live_sim",
    timestamp_override: datetime | None = None,
    use_live_velocity: bool = True,
) -> dict[str, Any]:
    """Create one realistic simulated transaction payload."""
    rng = random.Random()
    now = timestamp_override or datetime.now()

    if scenario == "Mostly Normal":
        roll = rng.random()
        archetype = "normal" if roll < 0.90 else ("suspicious" if roll < 0.97 else "fraud")
    elif scenario == "High Fraud Burst":
        roll = rng.random()
        archetype = "normal" if roll < 0.35 else ("suspicious" if roll < 0.65 else "fraud")
    else:  # Mixed (Realistic)
        roll = rng.random()
        archetype = "normal" if roll < 0.72 else ("suspicious" if roll < 0.88 else "fraud")

    home_location = rng.choice(DOMESTIC_LOCATIONS)
    live_vel = get_recent_velocity_metrics() if use_live_velocity else {"tx_1m": 1, "tx_1h": 2, "recent_flagged": 0}

    if archetype == "normal":
        category = rng.choice(
            ["Groceries", "Dining & Food", "Fuel & Transport", "Utilities & Bills", "Healthcare", "Retail & Apparel", "Online Marketplace"]
        )
        amount = round(rng.uniform(180.0, 14500.0), 2)
        location = home_location
        is_intl = 0
        is_unusual_loc = 0
        is_new_device = int(rng.random() < 0.06)
        tx_freq_1m = max(1, min(2, rng.choice([1, 1, 1, 2])))
        tx_freq_1h = max(tx_freq_1m, live_vel["tx_1h"] + rng.randint(0, 3))
        recent_flagged = 0
        hour = now.hour
        channel = rng.choice(["UPI", "UPI", "Debit Card", "Credit Card", "Digital Wallet"])
        device_type = rng.choice(["Mobile App", "Mobile App", "POS Terminal", "Web Browser"])
    elif archetype == "suspicious":
        category = rng.choice(["Electronics", "Travel & Flights", "Online Marketplace", "Retail & Apparel", "Wire Transfer"])
        amount = round(rng.uniform(28000.0, 78000.0), 2)
        is_intl = int(rng.random() < 0.25)
        if is_intl:
            location = rng.choice(INTERNATIONAL_LOCATIONS)
            is_unusual_loc = 1
        else:
            is_unusual_loc = int(rng.random() < 0.65)
            location = (
                rng.choice([loc for loc in DOMESTIC_LOCATIONS if loc != home_location])
                if is_unusual_loc
                else home_location
            )
        is_new_device = int(rng.random() < 0.55)
        tx_freq_1m = rng.choice([2, 3, 4])
        tx_freq_1h = max(tx_freq_1m + 2, rng.randint(4, 10))
        recent_flagged = rng.choice([0, 1])
        hour = rng.choice([now.hour, 1, 2, 23])
        channel = rng.choice(["Credit Card", "Net Banking", "UPI"])
        device_type = rng.choice(["Web Browser", "Mobile App"])
    else:  # fraud
        category = rng.choice(["Crypto & Forex", "Wire Transfer", "Luxury & Jewelry", "Electronics", "Travel & Flights"])
        fraud_style = rng.choice(["high_value", "velocity", "intl_takeover"])
        if fraud_style == "high_value":
            amount = round(rng.uniform(85000.0, 245000.0), 2)
            tx_freq_1m = rng.choice([3, 4, 5, 6])
            recent_flagged = rng.choice([1, 2, 3])
            is_intl = int(rng.random() < 0.45)
        elif fraud_style == "velocity":
            amount = round(rng.uniform(32000.0, 96000.0), 2)
            tx_freq_1m = rng.choice([5, 6, 7])
            recent_flagged = rng.choice([2, 3, 4])
            is_intl = int(rng.random() < 0.30)
        else:
            amount = round(rng.uniform(55000.0, 195000.0), 2)
            tx_freq_1m = rng.choice([2, 3, 4, 5])
            recent_flagged = rng.choice([1, 2, 3])
            is_intl = 1

        if is_intl:
            location = rng.choice(INTERNATIONAL_LOCATIONS)
            is_unusual_loc = 1
        else:
            location = rng.choice([loc for loc in DOMESTIC_LOCATIONS if loc != home_location])
            is_unusual_loc = 1
        is_new_device = 1
        tx_freq_1h = max(tx_freq_1m + 4, rng.randint(8, 22))
        hour = rng.choice([0, 1, 2, 3, 23])
        channel = rng.choice(["Credit Card", "Net Banking", "UPI"])
        device_type = rng.choice(["Web Browser", "Web Browser", "Mobile App"])

    merchant_name = rng.choice(MERCHANTS_BY_CATEGORY[category])
    ts = now.replace(hour=hour % 24)

    return {
        "transaction_id": f"SIM-{uuid.uuid4().hex[:8].upper()}",
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "amount": amount,
        "merchant_name": merchant_name,
        "merchant_category": category,
        "location": location,
        "home_location": home_location,
        "channel": channel,
        "device_type": device_type,
        "tx_freq_1m": tx_freq_1m,
        "tx_freq_1h": tx_freq_1h,
        "recent_flagged_count": recent_flagged,
        "is_international": is_intl,
        "is_new_device": is_new_device,
        "is_unusual_location": is_unusual_loc,
        "hour_of_day": hour % 24,
        "day_of_week": ts.weekday(),
        "is_simulated": True,
        "source": source,
    }


def seed_initial_transactions(target_count: int = 36) -> int:
    """Populate initial demo transactions once when SQLite is empty."""
    if not models_ready() or count_transactions() > 0:
        return 0

    now = datetime.now()
    created = 0
    for idx in range(target_count):
        ts = now - timedelta(minutes=(target_count - idx) * 2)
        # Keep realistic mix with a few high-risk alerts visible immediately
        scenario = "High Fraud Burst" if idx % 11 == 0 else "Mostly Normal"
        tx = generate_simulated_transaction(
            scenario=scenario,
            source="seed",
            timestamp_override=ts,
            use_live_velocity=False,
        )
        predict_and_store_transaction(tx)
        created += 1
    return created


class LiveTransactionSimulator:
    """Thread-safe singleton background generator for simulated incoming transactions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.interval_seconds: float = 3.0
        self.scenario: str = "Mixed (Realistic)"
        self.state: str = "stopped"  # "running" | "paused" | "stopped"
        self.generated_count: int = 0
        self.high_risk_count: int = 0
        self.last_error: str | None = None
        self.last_tx: dict[str, Any] | None = None

    def configure(self, interval_seconds: float | None = None, scenario: str | None = None) -> None:
        with self._lock:
            if interval_seconds is not None:
                self.interval_seconds = float(max(0.8, min(30.0, interval_seconds)))
            if scenario is not None:
                self.scenario = str(scenario)

    def start(self, interval_seconds: float | None = None, scenario: str | None = None) -> None:
        self.configure(interval_seconds=interval_seconds, scenario=scenario)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._pause_event.clear()
                self.state = "running"
                self.last_error = None
                return

            self._stop_event.clear()
            self._pause_event.clear()
            self.state = "running"
            self.last_error = None
            self._thread = threading.Thread(
                target=self._run_loop,
                name="LiveFraudSimulator",
                daemon=True,
            )
            self._thread.start()

    def pause(self) -> None:
        with self._lock:
            if self.state == "running":
                self._pause_event.set()
                self.state = "paused"

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._pause_event.clear()
            self.state = "stopped"
            thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=1.5)
        with self._lock:
            self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                interval = self.interval_seconds
                scenario = self.scenario
                paused = self._pause_event.is_set()

            if paused:
                self._stop_event.wait(0.25)
                continue

            try:
                if models_ready():
                    tx = generate_simulated_transaction(
                        scenario=scenario,
                        source="live_sim",
                        use_live_velocity=True,
                    )
                    outcome = predict_and_store_transaction(tx)
                    with self._lock:
                        self.generated_count += 1
                        if outcome["prediction"]["risk_level"] == "High Risk":
                            self.high_risk_count += 1
                        self.last_tx = {
                            "transaction_id": outcome["transaction"]["transaction_id"],
                            "amount": outcome["transaction"]["amount"],
                            "merchant_name": outcome["transaction"]["merchant_name"],
                            "location": outcome["transaction"]["location"],
                            "risk_score": outcome["prediction"]["risk_score"],
                            "risk_level": outcome["prediction"]["risk_level"],
                            "status_label": outcome["prediction"]["status_label"],
                            "timestamp": outcome["transaction"]["timestamp"],
                        }
                        self.last_error = None
            except Exception as exc:  # pragma: no cover - defensive logging
                with self._lock:
                    self.last_error = str(exc)

            self._stop_event.wait(interval)

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._thread is not None and self._thread.is_alive()
            effective_state = self.state if alive else "stopped"
            return {
                "state": effective_state,
                "is_running": effective_state == "running",
                "is_paused": effective_state == "paused",
                "interval_seconds": self.interval_seconds,
                "scenario": self.scenario,
                "generated_count": self.generated_count,
                "high_risk_count": self.high_risk_count,
                "last_error": self.last_error,
                "last_tx": dict(self.last_tx) if self.last_tx else None,
            }


_SIMULATOR_LOCK = threading.Lock()
_SIMULATOR_INSTANCE: LiveTransactionSimulator | None = None


def get_simulator() -> LiveTransactionSimulator:
    """Return the process-wide LiveTransactionSimulator singleton."""
    global _SIMULATOR_INSTANCE
    with _SIMULATOR_LOCK:
        if _SIMULATOR_INSTANCE is None:
            _SIMULATOR_INSTANCE = LiveTransactionSimulator()
        return _SIMULATOR_INSTANCE
