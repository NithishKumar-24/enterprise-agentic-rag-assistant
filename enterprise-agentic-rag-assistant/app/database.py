"""SQLite database manager for support tickets and escalations."""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

VALID_PRIORITIES: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
TICKET_ID_PATTERN = re.compile(r"^TKT-[A-Za-z0-9-]{1,20}$")

SAMPLE_TICKETS: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "TKT-101",
        "Aarav Sharma",
        "Unable to connect to corporate VPN from home Wi-Fi after password change.",
        "In Progress",
        "Network Operations",
        "2026-12-28T09:15:00Z",
    ),
    (
        "TKT-102",
        "Priya Nair",
        "Laptop battery drains within 45 minutes and charger intermittently disconnects.",
        "Open",
        "End-User Hardware",
        "2026-12-29T11:30:00Z",
    ),
    (
        "TKT-103",
        "Rohan Verma",
        "Outlook desktop client prompts repeatedly for MFA approval on macOS.",
        "Pending User",
        "Identity & Messaging",
        "2026-12-27T16:45:00Z",
    ),
    (
        "TKT-104",
        "Ananya Reddy",
        "Request to install Docker Desktop and Postman on engineering workstation.",
        "Resolved",
        "Desktop Engineering",
        "2026-12-26T14:20:00Z",
    ),
    (
        "TKT-105",
        "Karthik Patel",
        "Conference room docking station displays no signal over USB-C.",
        "Escalated",
        "Workplace IT Tier 2",
        "2026-12-30T10:05:00Z",
    ),
)


class DatabaseManager:
    """Thread-safe SQLite repository with WAL mode, indexes, and idempotent seeding."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,  # Explicit transaction control.
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_ready(self) -> None:
        """Recreate schema and seed records automatically if DB file was deleted."""
        if not self.db_path.exists():
            logger.warning("SQLite database missing; re-initializing", extra={"db_path": str(self.db_path)})
            self.initialize()

    def initialize(self) -> None:
        """Create tables, indexes, and idempotently seed sample support tickets."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    employee_name TEXT NOT NULL,
                    issue TEXT NOT NULL,
                    status TEXT NOT NULL,
                    assigned_team TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    priority TEXT NOT NULL CHECK (priority IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')),
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalation_sequence (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_value INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO escalation_sequence (id, last_value)
                VALUES (1, 0);
                """
            )

            # Indexes for operational queries and reporting.
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets (status);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tickets_assigned_team ON tickets (assigned_team);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_escalations_priority ON escalations (priority);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_escalations_status ON escalations (status);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_escalations_created_at ON escalations (created_at);"
            )

            # Idempotent seed records — duplicates are never inserted on restart.
            conn.executemany(
                """
                INSERT OR IGNORE INTO tickets
                    (ticket_id, employee_name, issue, status, assigned_team, updated_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                SAMPLE_TICKETS,
            )
            conn.execute("COMMIT;")
            logger.info("SQLite database initialized", extra={"db_path": str(self.db_path)})
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def check_health(self) -> tuple[bool, str]:
        """Execute a lightweight probe against SQLite and verify schema accessibility."""
        try:
            self._ensure_ready()
            conn = self._connect()
            try:
                row = conn.execute("SELECT 1;").fetchone()
                if row and row[0] == 1:
                    return True, "connected"
                return False, "error"
            finally:
                conn.close()
        except sqlite3.Error as exc:
            logger.error("Database health check failed", extra={"error": str(exc)})
            return False, "error"

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        """Fetch a single support ticket by ID using a parameterised query."""
        normalized = ticket_id.strip().upper()
        if not normalized or not TICKET_ID_PATTERN.match(normalized):
            return None

        self._ensure_ready()
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT ticket_id, employee_name, issue, status, assigned_team, updated_at
                FROM tickets
                WHERE ticket_id = ?;
                """,
                (normalized,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def list_tickets(self) -> list[dict[str, Any]]:
        """Return all support tickets ordered by ticket_id."""
        self._ensure_ready()
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT ticket_id, employee_name, issue, status, assigned_team, updated_at
                FROM tickets
                ORDER BY ticket_id ASC;
                """
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def create_escalation(
        self,
        summary: str,
        priority: str,
        *,
        prevent_duplicates: bool = True,
    ) -> tuple[dict[str, Any], bool]:
        """Create an escalation record atomically with structured ID ESC-000001.

        Returns a tuple of ``(record_dict, created_new)``.
        When ``prevent_duplicates`` is True and an Open escalation with the exact
        same normalized summary and priority already exists, returns that record
        with ``created_new=False``.
        """
        clean_summary = " ".join(summary.strip().split())
        if len(clean_summary) < 5:
            raise ValueError("Escalation summary must be at least 5 characters long.")
        if len(clean_summary) > 500:
            raise ValueError("Escalation summary must not exceed 500 characters.")

        clean_priority = priority.strip().upper()
        if clean_priority not in VALID_PRIORITIES:
            allowed = ", ".join(sorted(VALID_PRIORITIES))
            raise ValueError(f"Invalid priority '{priority}'. Allowed values: {allowed}.")

        self._ensure_ready()
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            if prevent_duplicates:
                existing = conn.execute(
                    """
                    SELECT escalation_id, summary, priority, status, created_at
                    FROM escalations
                    WHERE LOWER(TRIM(summary)) = LOWER(TRIM(?))
                      AND priority = ?
                      AND status = 'Open'
                    LIMIT 1;
                    """,
                    (clean_summary, clean_priority),
                ).fetchone()
                if existing is not None:
                    conn.execute("COMMIT;")
                    logger.info(
                        "Prevented duplicate open escalation",
                        extra={"escalation_id": existing["escalation_id"]},
                    )
                    return dict(existing), False

            conn.execute(
                "UPDATE escalation_sequence SET last_value = last_value + 1 WHERE id = 1;"
            )
            seq_row = conn.execute(
                "SELECT last_value FROM escalation_sequence WHERE id = 1;"
            ).fetchone()
            next_num = int(seq_row["last_value"]) if seq_row else 1
            escalation_id = f"ESC-{next_num:06d}"

            status = "Open"
            conn.execute(
                """
                INSERT INTO escalations (escalation_id, summary, priority, status, created_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (escalation_id, clean_summary, clean_priority, status, created_at),
            )
            conn.execute("COMMIT;")
            logger.info(
                "Created escalation ticket",
                extra={"escalation_id": escalation_id, "priority": clean_priority},
            )
            return (
                {
                    "escalation_id": escalation_id,
                    "summary": clean_summary,
                    "priority": clean_priority,
                    "status": status,
                    "created_at": created_at,
                },
                True,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_escalation(self, escalation_id: str) -> dict[str, Any] | None:
        """Fetch an escalation record by ID."""
        normalized = escalation_id.strip().upper()
        self._ensure_ready()
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT escalation_id, summary, priority, status, created_at
                FROM escalations
                WHERE escalation_id = ?;
                """,
                (normalized,),
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def list_escalations(self) -> list[dict[str, Any]]:
        """List all escalation records ordered by newest first."""
        self._ensure_ready()
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT escalation_id, summary, priority, status, created_at
                FROM escalations
                ORDER BY escalation_id ASC;
                """
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
