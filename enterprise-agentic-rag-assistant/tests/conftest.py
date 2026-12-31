from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import database, main, guardrails


@pytest.fixture(autouse=True)
def disable_external_guardrail(monkeypatch):
    monkeypatch.setattr(guardrails, "_groq_classifier", lambda: None)


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        database,
        "settings",
        SimpleNamespace(database_path=tmp_path / "api-support.db"),
    )
    monkeypatch.setattr(main.rag_service, "initialize", lambda: 0)
    with TestClient(main.app) as client:
        yield client
