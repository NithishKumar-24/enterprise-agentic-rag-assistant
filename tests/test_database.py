"""Tests for SQLite initialization, seeding, ticket lookup, and escalations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.database import DatabaseManager


def test_database_creation_wal_mode_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "support.db"
    db = DatabaseManager(db_path)
    db.initialize()

    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert journal_mode.lower() == "wal"

        indexes = {
            row[1]
            for row in conn.execute("PRAGMA index_list('tickets');").fetchall()
        } | {
            row[1]
            for row in conn.execute("PRAGMA index_list('escalations');").fetchall()
        }
        assert "idx_tickets_status" in indexes
        assert "idx_escalations_priority" in indexes
    finally:
        conn.close()


def test_sample_ticket_seeding_is_idempotent(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "support.db")
    db.initialize()
    db.initialize()

    tickets = db.list_tickets()
    ticket_ids = [t["ticket_id"] for t in tickets]
    assert ticket_ids == ["TKT-101", "TKT-102", "TKT-103", "TKT-104", "TKT-105"]
    assert len({t["status"] for t in tickets}) >= 4


def test_ticket_lookup_and_sql_injection_safety(db_manager: DatabaseManager) -> None:
    found = db_manager.get_ticket("tkt-101")
    assert found is not None
    assert found["ticket_id"] == "TKT-101"
    assert found["assigned_team"] == "Network Operations"

    assert db_manager.get_ticket("TKT-999") is None
    assert db_manager.get_ticket("TKT-101' OR '1'='1") is None


def test_escalation_creation_sequence_and_duplicate_prevention(db_manager: DatabaseManager) -> None:
    first, created_first = db_manager.create_escalation(
        summary="VPN issue unresolved after password reset",
        priority="high",
    )
    assert created_first is True
    assert first["escalation_id"] == "ESC-000001"
    assert first["priority"] == "HIGH"
    assert first["status"] == "Open"

    dup, created_dup = db_manager.create_escalation(
        summary="  VPN issue unresolved after password reset ",
        priority="HIGH",
    )
    assert created_dup is False
    assert dup["escalation_id"] == "ESC-000001"

    second, created_second = db_manager.create_escalation(
        summary="Laptop fails to boot after BIOS update",
        priority="CRITICAL",
    )
    assert created_second is True
    assert second["escalation_id"] == "ESC-000002"


def test_escalation_priority_and_summary_validation(db_manager: DatabaseManager) -> None:
    with pytest.raises(ValueError):
        db_manager.create_escalation(summary="Valid issue summary", priority="URGENT")
    with pytest.raises(ValueError):
        db_manager.create_escalation(summary="No", priority="LOW")


def test_missing_database_file_recovers_automatically(tmp_path: Path) -> None:
    db_path = tmp_path / "support.db"
    db = DatabaseManager(db_path)
    db.initialize()
    db_path.unlink()

    recovered = db.get_ticket("TKT-103")
    assert recovered is not None
    assert recovered["ticket_id"] == "TKT-103"
    assert db_path.exists()
