"""Thread-safe SQLite backend for transactions, fraud alerts, rule config, and audit logs."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any, Generator

import pandas as pd

from config import DB_PATH, DEFAULT_RULE_CONFIG

_DB_LOCK = threading.RLock()


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    """Yield a WAL-mode SQLite connection configured with busy timeout and Row factory."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables, indexes, and default rule configuration if missing."""
    with _DB_LOCK, get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT UNIQUE NOT NULL,
                timestamp TEXT NOT NULL,
                amount REAL NOT NULL,
                merchant_name TEXT NOT NULL,
                merchant_category TEXT NOT NULL,
                location TEXT NOT NULL,
                home_location TEXT NOT NULL,
                channel TEXT NOT NULL,
                device_type TEXT NOT NULL,
                tx_freq_1m INTEGER NOT NULL,
                tx_freq_1h INTEGER NOT NULL,
                recent_flagged_count INTEGER NOT NULL,
                is_international INTEGER NOT NULL DEFAULT 0,
                is_new_device INTEGER NOT NULL DEFAULT 0,
                is_unusual_location INTEGER NOT NULL DEFAULT 0,
                ml_model_used TEXT NOT NULL,
                rf_probability REAL NOT NULL,
                xgb_probability REAL NOT NULL,
                ml_probability REAL NOT NULL,
                rule_score REAL NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                status_label TEXT NOT NULL,
                triggered_rules TEXT NOT NULL,
                reasons TEXT NOT NULL,
                admin_decision TEXT NOT NULL DEFAULT 'Pending',
                is_simulated INTEGER NOT NULL DEFAULT 1,
                source TEXT NOT NULL DEFAULT 'live_sim',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS fraud_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id TEXT UNIQUE NOT NULL,
                transaction_id TEXT UNIQUE NOT NULL,
                risk_score INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                summary_reason TEXT NOT NULL,
                alert_status TEXT NOT NULL DEFAULT 'Open',
                created_at TEXT NOT NULL,
                resolved_at TEXT,
                FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS admin_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_id TEXT NOT NULL,
                action TEXT NOT NULL,
                analyst_note TEXT NOT NULL DEFAULT '',
                performed_at TEXT NOT NULL,
                FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS rule_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_tx_risk_level ON transactions(risk_level);
            CREATE INDEX IF NOT EXISTS idx_tx_created ON transactions(id DESC);
            CREATE INDEX IF NOT EXISTS idx_alerts_status ON fraud_alerts(alert_status, id DESC);
            """
        )
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for key, val in DEFAULT_RULE_CONFIG.items():
            conn.execute(
                "INSERT OR IGNORE INTO rule_config (key, value, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(val), now_str),
            )
        conn.commit()


def get_rule_config() -> dict[str, Any]:
    """Fetch current configurable thresholds merged with defaults."""
    init_db()
    cfg = dict(DEFAULT_RULE_CONFIG)
    with get_connection() as conn:
        rows = conn.execute("SELECT key, value FROM rule_config").fetchall()
    for row in rows:
        try:
            cfg[row["key"]] = json.loads(row["value"])
        except (TypeError, json.JSONDecodeError):
            cfg[row["key"]] = row["value"]
    return cfg


def update_rule_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Persist updated rule configuration thresholds."""
    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _DB_LOCK, get_connection() as conn:
        for key, val in updates.items():
            conn.execute(
                """
                INSERT INTO rule_config (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                """,
                (key, json.dumps(val), now_str),
            )
        conn.commit()
    return get_rule_config()


def save_transaction_result(tx: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Atomically store a scored transaction and create a deduplicated alert if flagged."""
    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tx_id = str(tx.get("transaction_id") or f"TXN-{uuid.uuid4().hex[:8].upper()}")
    risk_level = str(result["risk_level"])
    risk_score = int(result["risk_score"])

    alert_created = False
    alert_id: str | None = None

    with _DB_LOCK, get_connection() as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO transactions (
                transaction_id, timestamp, amount, merchant_name, merchant_category,
                location, home_location, channel, device_type,
                tx_freq_1m, tx_freq_1h, recent_flagged_count,
                is_international, is_new_device, is_unusual_location,
                ml_model_used, rf_probability, xgb_probability, ml_probability,
                rule_score, risk_score, risk_level, status_label,
                triggered_rules, reasons, admin_decision, is_simulated, source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                tx_id,
                str(tx.get("timestamp", now_str)),
                round(float(tx.get("amount", 0.0)), 2),
                str(tx.get("merchant_name", "Unknown")),
                str(tx.get("merchant_category", "Online Marketplace")),
                str(tx.get("location", "Unknown")),
                str(tx.get("home_location", "Mumbai, IN")),
                str(tx.get("channel", "UPI")),
                str(tx.get("device_type", "Mobile App")),
                int(tx.get("tx_freq_1m", 1)),
                int(tx.get("tx_freq_1h", 1)),
                int(tx.get("recent_flagged_count", 0)),
                int(bool(tx.get("is_international", 0))),
                int(bool(tx.get("is_new_device", 0))),
                int(bool(tx.get("is_unusual_location", 0))),
                str(result.get("ml_model_used", "XGBoost")),
                float(result.get("rf_probability", 0.0)),
                float(result.get("xgb_probability", 0.0)),
                float(result.get("ml_probability", 0.0)),
                float(result.get("rule_score", 0.0)),
                risk_score,
                risk_level,
                str(result.get("status_label", "Normal")),
                json.dumps(result.get("triggered_rules", [])),
                json.dumps(result.get("reasons", [])),
                "Pending" if risk_level in {"Medium Risk", "High Risk"} else "Auto-Cleared",
                int(bool(tx.get("is_simulated", True))),
                str(tx.get("source", "manual_sim")),
                now_str,
            ),
        )
        inserted = cur.rowcount > 0

        if inserted and risk_level in {"Medium Risk", "High Risk"}:
            alert_id = f"ALT-{uuid.uuid4().hex[:8].upper()}"
            alert_cur = conn.execute(
                """
                INSERT OR IGNORE INTO fraud_alerts (
                    alert_id, transaction_id, risk_score, risk_level,
                    summary_reason, alert_status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'Open', ?)
                """,
                (
                    alert_id,
                    tx_id,
                    risk_score,
                    risk_level,
                    str(result.get("summary_reason", "Flagged by hybrid detection engine.")),
                    now_str,
                ),
            )
            alert_created = alert_cur.rowcount > 0
        conn.commit()

    return {
        "transaction_id": tx_id,
        "inserted": inserted,
        "alert_created": alert_created,
        "alert_id": alert_id,
    }


def get_recent_velocity_metrics(
    window_seconds: int = 60,
    alert_window_seconds: int = 600,
) -> dict[str, int]:
    """Compute recent live transaction counts from SQLite for context-aware checks."""
    init_db()
    now = datetime.now()
    cut_1m = (now - timedelta(seconds=window_seconds)).strftime("%Y-%m-%d %H:%M:%S")
    cut_1h = (now - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    cut_alert = (now - timedelta(seconds=alert_window_seconds)).strftime("%Y-%m-%d %H:%M:%S")

    with get_connection() as conn:
        tx_1m = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE created_at >= ?", (cut_1m,)
        ).fetchone()[0]
        tx_1h = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE created_at >= ?", (cut_1h,)
        ).fetchone()[0]
        recent_flagged = conn.execute(
            "SELECT COUNT(*) FROM fraud_alerts WHERE created_at >= ? AND risk_level IN ('Medium Risk', 'High Risk')",
            (cut_alert,),
        ).fetchone()[0]

    return {
        "tx_1m": int(tx_1m),
        "tx_1h": int(tx_1h),
        "recent_flagged": int(recent_flagged),
    }


def count_transactions() -> int:
    """Return total stored transactions."""
    init_db()
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])


def get_summary_stats() -> dict[str, Any]:
    """Compute live KPI metrics directly from SQLite."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN risk_level = 'High Risk' THEN 1 ELSE 0 END) AS high_risk,
                SUM(CASE WHEN risk_level = 'Medium Risk' THEN 1 ELSE 0 END) AS medium_risk,
                SUM(CASE WHEN risk_level = 'Low Risk' THEN 1 ELSE 0 END) AS low_risk,
                COALESCE(AVG(risk_score), 0) AS avg_risk_score,
                COALESCE(SUM(amount), 0) AS total_amount,
                COALESCE(SUM(CASE WHEN risk_level = 'High Risk' THEN amount ELSE 0 END), 0) AS flagged_amount,
                SUM(CASE WHEN admin_decision = 'Blocked' THEN 1 ELSE 0 END) AS blocked_count
            FROM transactions
            """
        ).fetchone()
        open_alerts = int(
            conn.execute("SELECT COUNT(*) FROM fraud_alerts WHERE alert_status = 'Open'").fetchone()[0]
        )
        open_high = int(
            conn.execute(
                "SELECT COUNT(*) FROM fraud_alerts WHERE alert_status = 'Open' AND risk_level = 'High Risk'"
            ).fetchone()[0]
        )

    total = int(row["total"] or 0)
    high_risk = int(row["high_risk"] or 0)
    medium_risk = int(row["medium_risk"] or 0)
    low_risk = int(row["low_risk"] or 0)
    fraud_rate = ((high_risk + medium_risk) / total * 100.0) if total > 0 else 0.0
    high_rate = (high_risk / total * 100.0) if total > 0 else 0.0

    return {
        "total": total,
        "high_risk": high_risk,
        "medium_risk": medium_risk,
        "low_risk": low_risk,
        "normal": low_risk,
        "fraud_detection_rate": round(fraud_rate, 1),
        "high_risk_rate": round(high_rate, 1),
        "avg_risk_score": round(float(row["avg_risk_score"] or 0.0), 1),
        "total_amount": round(float(row["total_amount"] or 0.0), 2),
        "flagged_amount": round(float(row["flagged_amount"] or 0.0), 2),
        "blocked_count": int(row["blocked_count"] or 0),
        "open_alerts": open_alerts,
        "open_high_alerts": open_high,
    }


def _decode_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for json_col in ("triggered_rules", "reasons"):
        if json_col in d and isinstance(d[json_col], str):
            try:
                d[json_col] = json.loads(d[json_col])
            except json.JSONDecodeError:
                d[json_col] = []
    return d


def get_transactions(
    limit: int = 250,
    search: str | None = None,
    risk_levels: list[str] | None = None,
    decisions: list[str] | None = None,
    sources: list[str] | None = None,
) -> pd.DataFrame:
    """Query transactions with parameterized filtering for history and live feeds."""
    init_db()
    clauses: list[str] = []
    params: list[Any] = []

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        clauses.append(
            "(transaction_id LIKE ? OR merchant_name LIKE ? OR location LIKE ? OR merchant_category LIKE ?)"
        )
        params.extend([pattern, pattern, pattern, pattern])

    if risk_levels:
        placeholders = ",".join("?" for _ in risk_levels)
        clauses.append(f"risk_level IN ({placeholders})")
        params.extend(risk_levels)

    if decisions:
        placeholders = ",".join("?" for _ in decisions)
        clauses.append(f"admin_decision IN ({placeholders})")
        params.extend(decisions)

    if sources:
        placeholders = ",".join("?" for _ in sources)
        clauses.append(f"source IN ({placeholders})")
        params.extend(sources)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM transactions {where_sql} ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([_decode_row(r) for r in rows])


def get_transaction_by_id(transaction_id: str) -> dict[str, Any] | None:
    """Fetch a single transaction record with decoded rules and reasons."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM transactions WHERE transaction_id = ?", (transaction_id,)
        ).fetchone()
    return _decode_row(row) if row else None


def get_alerts(
    status_filter: str = "Open",
    risk_levels: list[str] | None = None,
    limit: int = 200,
) -> pd.DataFrame:
    """Join fraud alerts with full transaction details."""
    init_db()
    clauses: list[str] = []
    params: list[Any] = []

    if status_filter and status_filter != "All":
        clauses.append("a.alert_status = ?")
        params.append(status_filter)

    if risk_levels:
        placeholders = ",".join("?" for _ in risk_levels)
        clauses.append(f"a.risk_level IN ({placeholders})")
        params.extend(risk_levels)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT
            a.id AS alert_pk,
            a.alert_id,
            a.transaction_id,
            a.risk_score,
            a.risk_level,
            a.summary_reason,
            a.alert_status,
            a.created_at AS alert_created_at,
            a.resolved_at,
            t.timestamp,
            t.amount,
            t.merchant_name,
            t.merchant_category,
            t.location,
            t.home_location,
            t.channel,
            t.device_type,
            t.ml_probability,
            t.rf_probability,
            t.xgb_probability,
            t.ml_model_used,
            t.rule_score,
            t.status_label,
            t.triggered_rules,
            t.reasons,
            t.admin_decision,
            t.is_simulated,
            t.source
        FROM fraud_alerts a
        JOIN transactions t ON t.transaction_id = a.transaction_id
        {where_sql}
        ORDER BY a.id DESC
        LIMIT ?
    """
    params.append(int(limit))

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([_decode_row(r) for r in rows])


def get_latest_high_risk_alert() -> dict[str, Any] | None:
    """Return the most recent High Risk alert for real-time notifications."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT a.id AS alert_pk, a.alert_id, a.transaction_id, a.risk_score,
                   a.risk_level, a.summary_reason, a.created_at,
                   t.amount, t.merchant_name, t.location
            FROM fraud_alerts a
            JOIN transactions t ON t.transaction_id = a.transaction_id
            WHERE a.risk_level = 'High Risk' AND a.alert_status = 'Open'
            ORDER BY a.id DESC
            LIMIT 1
            """
        ).fetchone()
    return dict(row) if row else None


def record_admin_action(
    transaction_id: str,
    action: str,
    analyst_note: str = "",
) -> bool:
    """Record an Approve or Block analyst decision atomically."""
    if action not in {"Approved", "Blocked"}:
        raise ValueError(f"Unsupported admin action: {action}")

    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _DB_LOCK, get_connection() as conn:
        cur = conn.execute(
            "UPDATE transactions SET admin_decision = ? WHERE transaction_id = ?",
            (action, transaction_id),
        )
        if cur.rowcount == 0:
            return False
        conn.execute(
            """
            UPDATE fraud_alerts
            SET alert_status = ?, resolved_at = ?
            WHERE transaction_id = ?
            """,
            (action, now_str, transaction_id),
        )
        conn.execute(
            """
            INSERT INTO admin_actions (transaction_id, action, analyst_note, performed_at)
            VALUES (?, ?, ?, ?)
            """,
            (transaction_id, action, analyst_note.strip(), now_str),
        )
        conn.commit()
    return True


def get_admin_actions(limit: int = 50) -> pd.DataFrame:
    """Return recent analyst decision audit log."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT act.id, act.transaction_id, act.action, act.analyst_note,
                   act.performed_at, t.amount, t.merchant_name, t.risk_score, t.risk_level
            FROM admin_actions act
            LEFT JOIN transactions t ON t.transaction_id = act.transaction_id
            ORDER BY act.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()


def get_risk_distribution() -> pd.DataFrame:
    """Return transaction counts grouped by risk tier in canonical order."""
    stats = get_summary_stats()
    return pd.DataFrame(
        [
            {"risk_level": "Low Risk", "label": "Low Risk (Normal)", "count": stats["low_risk"]},
            {"risk_level": "Medium Risk", "label": "Medium Risk (Suspicious)", "count": stats["medium_risk"]},
            {"risk_level": "High Risk", "label": "High Risk (Fraudulent)", "count": stats["high_risk"]},
        ]
    )


def get_category_risk_stats() -> pd.DataFrame:
    """Aggregate transaction counts and flagged counts by merchant category."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                merchant_category AS category,
                COUNT(*) AS total,
                SUM(CASE WHEN risk_level = 'High Risk' THEN 1 ELSE 0 END) AS high_risk,
                SUM(CASE WHEN risk_level = 'Medium Risk' THEN 1 ELSE 0 END) AS medium_risk,
                ROUND(AVG(risk_score), 1) AS avg_risk
            FROM transactions
            GROUP BY merchant_category
            ORDER BY high_risk DESC, avg_risk DESC
            """
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()


def get_recent_trend(limit: int = 40) -> pd.DataFrame:
    """Return the latest transactions ordered chronologically for trend charts."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, transaction_id, timestamp, amount, risk_score, risk_level
            FROM transactions
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in reversed(rows)])
    df["short_id"] = df["transaction_id"].astype(str).str.slice(-6)
    return df


def clear_all_transactions() -> None:
    """Remove all stored transactions, alerts, and audit actions (preserves rule config)."""
    init_db()
    with _DB_LOCK, get_connection() as conn:
        conn.execute("DELETE FROM admin_actions")
        conn.execute("DELETE FROM fraud_alerts")
        conn.execute("DELETE FROM transactions")
        conn.commit()
