from __future__ import annotations

from app.database import (
    SAMPLE_TICKETS,
    check_ticket_status,
    create_escalation_ticket,
    get_connection,
    initialize_database,
)


def test_database_seeds_five_sample_tickets(tmp_path):
    db_path = tmp_path / "support.db"
    initialize_database(db_path)
    initialize_database(db_path)  # idempotent

    with get_connection(db_path) as conn:
        tickets = conn.execute("SELECT * FROM tickets ORDER BY ticket_id").fetchall()
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    assert len(tickets) == 5
    assert {row["ticket_id"] for row in tickets} == {row[0] for row in SAMPLE_TICKETS}
    assert {"tickets", "escalations"}.issubset(tables)


def test_ticket_lookup_is_case_insensitive(tmp_path):
    db_path = tmp_path / "support.db"
    initialize_database(db_path)
    record = check_ticket_status("tkt-101", db_path)
    assert record is not None
    assert record["ticket_id"] == "TKT-101"
    assert record["assigned_team"] == "IT Support"


def test_missing_ticket_returns_none(tmp_path):
    db_path = tmp_path / "support.db"
    initialize_database(db_path)
    assert check_ticket_status("TKT-999", db_path) is None


def test_escalation_is_persisted_and_validated(tmp_path):
    db_path = tmp_path / "support.db"
    initialize_database(db_path)
    result = create_escalation_ticket("Payroll portal unavailable", "high", db_path)
    assert result["escalation_id"].startswith("ESC-")
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT summary, priority, status FROM escalations WHERE escalation_id = ?",
            (result["escalation_id"],),
        ).fetchone()
    assert tuple(row) == ("Payroll portal unavailable", "high", "Open")


def test_escalation_rejects_invalid_priority(tmp_path):
    db_path = tmp_path / "support.db"
    initialize_database(db_path)
    try:
        create_escalation_ticket("Need help", "urgent", db_path)
    except ValueError as exc:
        assert "Priority must be one of" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Invalid priority should fail")
