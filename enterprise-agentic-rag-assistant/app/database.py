"""SQLite persistence for support tickets and escalations."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from app.config import settings


SAMPLE_TICKETS: tuple[tuple[str, str, str, str, str], ...] = (
    ("TKT-101", "Aarav Mehta", "VPN disconnects every few minutes", "In Progress", "IT Support"),
    ("TKT-102", "Priya Sharma", "Request for annual leave balance correction", "Open", "People Operations"),
    ("TKT-103", "Rohan Iyer", "Laptop battery drains rapidly", "In Progress", "IT Hardware"),
    ("TKT-104", "Ananya Rao", "Unable to access payroll portal", "Resolved", "IT Support"),
    ("TKT-105", "Kabir Nair", "Clarification on remote work eligibility", "Open", "People Operations"),
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection and always close it after use."""
    path = Path(db_path or settings.database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 15000")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(db_path: Path | str | None = None) -> None:
    """Create the schema and seed five sample tickets once, idempotently."""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(
            """CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                employee_name TEXT NOT NULL,
                issue TEXT NOT NULL,
                status TEXT NOT NULL,
                assigned_team TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS escalations (
                escalation_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                priority TEXT NOT NULL CHECK(priority IN ('low', 'medium', 'high', 'critical')),
                status TEXT NOT NULL DEFAULT 'Open',
                created_at TEXT NOT NULL
            )"""
        )
        stamp = utc_now()
        conn.executemany(
            """INSERT OR IGNORE INTO tickets
               (ticket_id, employee_name, issue, status, assigned_team, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(*row, stamp) for row in SAMPLE_TICKETS],
        )


def check_ticket_status(ticket_id: str, db_path: Path | str | None = None) -> dict[str, Any] | None:
    normalized = ticket_id.strip().upper()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """SELECT ticket_id, employee_name, issue, status, assigned_team, updated_at
               FROM tickets WHERE ticket_id = ?""",
            (normalized,),
        ).fetchone()
    return dict(row) if row else None


def create_escalation_ticket(
    summary: str, priority: str, db_path: Path | str | None = None
) -> dict[str, str]:
    cleaned_summary = summary.strip()
    if not cleaned_summary:
        raise ValueError("Escalation summary cannot be empty.")
    normalized_priority = priority.strip().lower()
    allowed_priorities = {"low", "medium", "high", "critical"}
    if normalized_priority not in allowed_priorities:
        raise ValueError(f"Priority must be one of: {', '.join(sorted(allowed_priorities))}.")
    escalation_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
    created_at = utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT INTO escalations (escalation_id, summary, priority, status, created_at)
               VALUES (?, ?, ?, 'Open', ?)""",
            (escalation_id, cleaned_summary, normalized_priority, created_at),
        )
    return {
        "escalation_id": escalation_id,
        "summary": cleaned_summary,
        "priority": normalized_priority,
        "status": "Open",
        "created_at": created_at,
    }
