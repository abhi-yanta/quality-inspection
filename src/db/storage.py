"""SQLite persistence for inspection records."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


class InspectionStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    line_id TEXT,
                    operator TEXT,
                    passed INTEGER NOT NULL,
                    quality_score REAL,
                    defect_count INTEGER,
                    primary_defect TEXT,
                    mode_used TEXT,
                    processing_ms REAL,
                    image_path TEXT,
                    result_json TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    alert_type TEXT,
                    message TEXT,
                    acknowledged INTEGER DEFAULT 0
                )
            """)
            conn.commit()

    def save(
        self,
        result: dict,
        line_id: str,
        operator: str,
        image_path: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO inspections
                (timestamp, line_id, operator, passed, quality_score, defect_count,
                 primary_defect, mode_used, processing_ms, image_path, result_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(),
                    line_id,
                    operator,
                    int(result["passed"]),
                    result["quality_score"],
                    result["defect_count"],
                    result.get("primary_defect"),
                    result.get("mode_used"),
                    result.get("processing_ms"),
                    image_path,
                    json.dumps(result),
                ),
            )
            conn.commit()
            return cursor.lastrowid or 0

    def save_alert(self, alert_type: str, message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO alerts (timestamp, alert_type, message) VALUES (?, ?, ?)",
                (datetime.utcnow().isoformat(), alert_type, message),
            )
            conn.commit()

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM inspections ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self, hours: int = 24) -> dict[str, Any]:
        since = (datetime.utcnow() - timedelta(hours=hours)).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN passed = 1 THEN 1 ELSE 0 END) as passed,
                    SUM(CASE WHEN passed = 0 THEN 1 ELSE 0 END) as rejected,
                    AVG(quality_score) as avg_score,
                    AVG(processing_ms) as avg_latency
                FROM inspections WHERE timestamp >= ?
                """,
                (since,),
            ).fetchone()

        total = row["total"] or 0
        passed = row["passed"] or 0
        return {
            "period_hours": hours,
            "total_inspections": total,
            "passed": passed,
            "rejected": row["rejected"] or 0,
            "pass_rate": round(passed / total * 100, 2) if total else 0.0,
            "avg_quality_score": round(row["avg_score"] or 0, 4),
            "avg_latency_ms": round(row["avg_latency"] or 0, 2),
        }

    def defect_breakdown(self, hours: int = 24) -> dict[str, int]:
        since = (datetime.utcnow() - timedelta(hours=hours)).isoformat()
        breakdown: dict[str, int] = {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT primary_defect FROM inspections WHERE timestamp >= ? AND passed = 0",
                (since,),
            ).fetchall()
        for row in rows:
            label = row["primary_defect"] or "unknown"
            breakdown[label] = breakdown.get(label, 0) + 1
        return breakdown

    def get_alerts(self, unacknowledged_only: bool = True) -> list[dict]:
        query = "SELECT * FROM alerts"
        if unacknowledged_only:
            query += " WHERE acknowledged = 0"
        query += " ORDER BY id DESC LIMIT 20"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]

    def cleanup_old(self, retention_days: int) -> int:
        cutoff = (datetime.utcnow() - timedelta(days=retention_days)).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM inspections WHERE timestamp < ?", (cutoff,)
            )
            conn.commit()
            return cursor.rowcount
