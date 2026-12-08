"""SQLite persistence for DiveSign gesture detection history."""

from __future__ import annotations

import csv
import io
import sqlite3
from pathlib import Path

from backend.app.schemas import DetectionRecord
from ml.monitor import DetectionStatus


class DetectionHistoryStore:
    """Lightweight SQLite store for detection events and history exports."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    status TEXT NOT NULL,
                    label TEXT,
                    confidence REAL,
                    is_priority INTEGER NOT NULL,
                    trigger_alert INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    disclaimer TEXT,
                    source TEXT
                )
                """
            )
            columns = {
                str(row["name"]) for row in conn.execute("PRAGMA table_info(detections)").fetchall()
            }
            if "source" not in columns:
                conn.execute("ALTER TABLE detections ADD COLUMN source TEXT")
            conn.commit()

    def add(self, record: DetectionRecord) -> DetectionRecord:
        """Insert a detection record and return it with its assigned ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO detections (
                    timestamp, status, label, confidence,
                    is_priority, trigger_alert, message, disclaimer, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.timestamp,
                    record.status.value,
                    record.label,
                    record.confidence,
                    int(record.is_priority),
                    int(record.trigger_alert),
                    record.message,
                    record.disclaimer,
                    record.source,
                ),
            )
            conn.commit()
            row_id = int(cursor.lastrowid) if cursor.lastrowid is not None else None
        return record.model_copy(update={"id": row_id})

    def list_records(
        self,
        *,
        priority_only: bool = False,
        label: str | None = None,
        status: DetectionStatus | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[DetectionRecord]:
        """Query stored detection records ordered newest-first."""
        clauses: list[str] = []
        params: list[object] = []

        if priority_only:
            clauses.append("is_priority = 1")
        if label:
            clauses.append("label = ?")
            params.append(label)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if search and search.strip():
            needle = f"%{search.strip().lower()}%"
            clauses.append(
                "(LOWER(COALESCE(label, '')) LIKE ? "
                "OR LOWER(COALESCE(source, '')) LIKE ? "
                "OR LOWER(message) LIKE ?)"
            )
            params.extend([needle, needle, needle])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, timestamp, status, label, confidence,
                       is_priority, trigger_alert, message, disclaimer, source
                FROM detections
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

        return [
            DetectionRecord(
                id=int(row["id"]),
                timestamp=float(row["timestamp"]),
                status=DetectionStatus(row["status"]),
                label=row["label"],
                confidence=row["confidence"],
                is_priority=bool(row["is_priority"]),
                trigger_alert=bool(row["trigger_alert"]),
                message=str(row["message"]),
                disclaimer=row["disclaimer"],
                source=row["source"],
            )
            for row in rows
        ]

    def count(self) -> int:
        """Return total number of stored detection rows."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM detections").fetchone()
        return int(row["cnt"]) if row else 0

    def clear(self) -> None:
        """Remove all stored detection history records."""
        with self._connect() as conn:
            conn.execute("DELETE FROM detections")
            conn.commit()

    def export_csv(
        self,
        *,
        priority_only: bool = False,
        label: str | None = None,
        status: DetectionStatus | None = None,
        search: str | None = None,
    ) -> str:
        """Serialize filtered detection records as CSV text."""
        records = self.list_records(
            priority_only=priority_only,
            label=label,
            status=status,
            search=search,
            limit=10_000,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "timestamp",
                "status",
                "label",
                "confidence",
                "is_priority",
                "trigger_alert",
                "message",
                "disclaimer",
                "source",
            ]
        )
        for item in records:
            writer.writerow(
                [
                    item.id,
                    item.timestamp,
                    item.status.value,
                    item.label or "",
                    "" if item.confidence is None else f"{item.confidence:.4f}",
                    item.is_priority,
                    item.trigger_alert,
                    item.message,
                    item.disclaimer or "",
                    item.source or "",
                ]
            )
        return buf.getvalue()
