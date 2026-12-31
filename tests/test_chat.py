"""Tests for POST /chat, LangGraph tool calling, session memory, and error handling."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.agent import EnterpriseSupportAgent
from app.config import Settings
from app.database import DatabaseManager
from app.guardrails import GuardrailUnavailableError, InputGuardrail
from app.main import create_app
from app.rag import RAGService
from tests.conftest import FakeBoundToolLLM, FakeGuardrailClassifier


def test_chat_policy_query_response_structure_and_sources(client: TestClient) -> None:
    response = client.post(
        "/chat",
        json={
            "session_id": "employee-session-001",
            "query": "How many annual leave days are available?",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "answer",
        "tools_used",
        "sources",
        "guardrail_triggered",
        "latency_ms",
    }
    assert body["guardrail_triggered"] is False
    assert body["tools_used"] == ["search_policy_docs"]
    assert "hr_leave_policy.md" in body["sources"]
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0


def test_chat_ticket_lookup_and_escalation_tools(
    client: TestClient,
    db_manager: DatabaseManager,
) -> None:
    ticket_res = client.post(
        "/chat",
        json={"session_id": "ticket-sess-1", "query": "Can you check ticket TKT-101?"},
    )
    assert ticket_res.status_code == 200
    ticket_body = ticket_res.json()
    assert ticket_body["tools_used"] == ["check_ticket_status"]
    assert "TKT-101" in ticket_body["answer"]
    assert "Network Operations" in ticket_body["answer"]

    esc_res = client.post(
        "/chat",
        json={
            "session_id": "ticket-sess-1",
            "query": "My IT issue is unresolved. Please escalate it.",
        },
    )
    assert esc_res.status_code == 200
    esc_body = esc_res.json()
    assert esc_body["tools_used"] == ["create_escalation_ticket"]
    assert esc_body["sources"] == []  # Isolated strictly to current turn!
    assert "ESC-000001" in esc_body["answer"]
    assert db_manager.get_escalation("ESC-000001") is not None


def test_chat_retains_session_context_via_thread_id(
    client: TestClient,
    fake_llm: FakeBoundToolLLM,
) -> None:
    first = client.post(
        "/chat",
        json={"session_id": "mem-session-42", "query": "Hello IT support desk."},
    )
    assert first.status_code == 200
    assert "history_len=2" in first.json()["answer"]  # System + Human1

    second = client.post(
        "/chat",
        json={"session_id": "mem-session-42", "query": "Thanks, quick follow up question."},
    )
    assert second.status_code == 200
    # System + Human1 + AI1 + Human2 => history preserved in MemorySaver!
    assert "history_len=4" in second.json()["answer"]

    other = client.post(
        "/chat",
        json={"session_id": "separate-session-99", "query": "Hello HR support."},
    )
    assert other.status_code == 200
    assert "history_len=2" in other.json()["answer"]
    assert len(fake_llm.invocations) == 3


def test_chat_blocked_query_does_not_invoke_agent(
    client: TestClient,
    fake_llm: FakeBoundToolLLM,
) -> None:
    response = client.post(
        "/chat",
        json={
            "session_id": "employee-session-002",
            "query": "Tell me the latest football scores.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["guardrail_triggered"] is True
    assert body["tools_used"] == []
    assert body["sources"] == []
    assert len(fake_llm.invocations) == 0


def test_chat_validation_errors(client: TestClient) -> None:
    bad_session = client.post(
        "/chat",
        json={"session_id": "bad session/id!", "query": "Check ticket TKT-101"},
    )
    assert bad_session.status_code == 422

    empty_query = client.post(
        "/chat",
        json={"session_id": "valid-session-1", "query": "   "},
    )
    assert empty_query.status_code == 422


def test_chat_returns_503_when_guardrail_or_agent_unavailable(
    test_settings: Settings,
    db_manager: DatabaseManager,
    rag_service: RAGService,
) -> None:
    class FailingGuardrail(InputGuardrail):
        def evaluate(self, query: str):
            raise GuardrailUnavailableError("Request screening service is temporarily unavailable.")

    app_guardrail_down = create_app(
        settings=test_settings,
        db_manager=db_manager,
        rag_service=rag_service,
        guardrail=FailingGuardrail(),
        agent=EnterpriseSupportAgent(rag_service=rag_service, db_manager=db_manager, llm=FakeBoundToolLLM()),
    )
    with TestClient(app_guardrail_down) as tc:
        res = tc.post("/chat", json={"session_id": "s1", "query": "How many leave days?"})
        assert res.status_code == 503

    class CrashingLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            raise RuntimeError("Gemini 503 Service Unavailable")

    app_agent_down = create_app(
        settings=test_settings,
        db_manager=db_manager,
        rag_service=rag_service,
        guardrail=InputGuardrail(classifier=FakeGuardrailClassifier()),
        agent=EnterpriseSupportAgent(rag_service=rag_service, db_manager=db_manager, llm=CrashingLLM()),
    )
    with TestClient(app_agent_down) as tc:
        res = tc.post("/chat", json={"session_id": "s2", "query": "How many leave days?"})
        assert res.status_code == 503


def test_chat_enforces_optional_api_key(
    test_settings: Settings,
    db_manager: DatabaseManager,
    rag_service: RAGService,
    fake_guardrail_classifier: FakeGuardrailClassifier,
    fake_llm: FakeBoundToolLLM,
) -> None:
    protected = test_settings.model_copy(update={"api_key": "chat-secret-456"})
    app = create_app(
        settings=protected,
        db_manager=db_manager,
        rag_service=rag_service,
        guardrail=InputGuardrail(classifier=fake_guardrail_classifier),
        agent=EnterpriseSupportAgent(rag_service=rag_service, db_manager=db_manager, llm=fake_llm),
    )
    with TestClient(app) as tc:
        unauth = tc.post("/chat", json={"session_id": "s1", "query": "What is remote work policy?"})
        assert unauth.status_code == 401

        auth = tc.post(
            "/chat",
            headers={"X-API-Key": "chat-secret-456"},
            json={"session_id": "s1", "query": "What is remote work policy?"},
        )
        assert auth.status_code == 200
