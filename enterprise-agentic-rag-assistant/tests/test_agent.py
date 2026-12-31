from __future__ import annotations

from types import SimpleNamespace

from app import agent


def test_local_policy_fallback_handles_unavailable_vector_index(monkeypatch):
    monkeypatch.setattr(
        agent,
        "search_policy_docs",
        lambda _query: (_ for _ in ()).throw(RuntimeError("FAISS not installed")),
    )
    result = agent._local_answer("How many annual leave days are available?")
    assert result.tools_used == ["search_policy_docs"]
    assert result.sources == []
    assert "temporarily unavailable" in result.answer


def test_langgraph_agent_uses_session_id_as_memory_thread(monkeypatch):
    class MockGraph:
        def __init__(self):
            self.received_config = None

        def invoke(self, _payload, config):
            self.received_config = config
            tool_message = SimpleNamespace(
                type="tool",
                content='{"sources": ["hr_leave_policy.md"]}',
            )
            ai_message = SimpleNamespace(
                type="ai",
                content="Annual leave is covered by the HR policy.",
                tool_calls=[{"name": "search_policy_docs"}],
            )
            return {"messages": [tool_message, ai_message]}

    graph = MockGraph()
    monkeypatch.setattr(agent, "_build_graph", lambda: graph)
    result = agent.run_agent("Annual leave policy", "session-42")
    assert graph.received_config == {"configurable": {"thread_id": "session-42"}}
    assert result.tools_used == ["search_policy_docs"]
    assert result.sources == ["hr_leave_policy.md"]
    assert result.answer.startswith("Annual leave")
