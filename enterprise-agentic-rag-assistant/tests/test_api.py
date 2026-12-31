from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from app import agent, guardrails, main
from app.agent import AgentResult
from app.guardrails import GuardrailDecision


def test_health_endpoint_is_available(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "degraded"}
    assert "vector_index" in response.json()


def test_chat_blocks_off_topic_before_agent_call(api_client, monkeypatch):
    monkeypatch.setattr(
        guardrails,
        "classify_query",
        lambda _: GuardrailDecision(False, "other", "off topic"),
    )
    monkeypatch.setattr(
        agent,
        "run_agent",
        lambda *_: (_ for _ in ()).throw(AssertionError("agent must not run")),
    )
    response = api_client.post(
        "/chat", json={"session_id": "test-session", "query": "Tell me a joke"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["guardrail_triggered"] is True
    assert body["tools_used"] == []
    assert "HR policies" in body["answer"]


def test_chat_returns_structured_agent_result(api_client, monkeypatch):
    monkeypatch.setattr(
        guardrails,
        "classify_query",
        lambda _: GuardrailDecision(True, "it", "relevant"),
    )
    monkeypatch.setattr(
        agent,
        "run_agent",
        lambda query, session_id: AgentResult(
            answer="Restart the VPN client and sign in again.",
            tools_used=["search_policy_docs"],
            sources=["it_support_guide.md"],
        ),
    )
    response = api_client.post(
        "/chat", json={"session_id": "test-session", "query": "How do I reset my VPN?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Restart")
    assert body["tools_used"] == ["search_policy_docs"]
    assert body["sources"] == ["it_support_guide.md"]
    assert body["guardrail_triggered"] is False
    assert body["latency_ms"] >= 0


def test_chat_validates_blank_fields(api_client):
    response = api_client.post("/chat", json={"session_id": " ", "query": " "})
    assert response.status_code == 422


def test_ingest_rejects_unsupported_extension(api_client):
    response = api_client.post(
        "/ingest", files={"file": ("malware.exe", b"not a supported document")}
    )
    assert response.status_code == 415


def test_ingest_accepts_supported_text_document(api_client, tmp_path, monkeypatch):
    from app import main

    monkeypatch.setattr(main, "settings", replace(main.settings, data_dir=tmp_path))
    monkeypatch.setattr(main.rag_service, "ingest_path", lambda _path: 2)
    response = api_client.post(
        "/ingest",
        files={"file": ("remote_work_update.md", b"Remote work policy update.", "text/markdown")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "remote_work_update.md"
    assert body["chunks_added"] == 2
    assert body["index_status"] == "ready"
