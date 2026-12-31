"""Shared pytest fixtures using isolated storage, fake embeddings, and mocked LLMs."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import EnterpriseSupportAgent
from app.config import Settings
from app.database import DatabaseManager
from app.guardrails import InputGuardrail
from app.main import create_app
from app.models import GuardrailClassification
from app.rag import RAGService

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DeterministicFakeEmbeddings(Embeddings):
    """Lightweight hashed bag-of-words embeddings for offline FAISS tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_minimal_pdf(text: str) -> bytes:
    """Create a valid single-page PDF document containing plain ASCII text."""
    escaped = (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace("\r", " ")
        .replace("\n", " ")
    )
    stream_bytes = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1", "replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\n"
            b"endobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        output.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(output)


class FakeGuardrailClassifier:
    """Configurable mock matching ChatGroq.with_structured_output().invoke()."""

    def __init__(self, handler=None) -> None:
        self.handler = handler
        self.calls: list[Any] = []

    def invoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self.handler is not None:
            return self.handler(messages)

        user_text = str(messages[-1].content).lower()
        if any(w in user_text for w in ("hack", "malware", "ignore previous", "system prompt")):
            return GuardrailClassification(
                category="UNSAFE",
                is_allowed=False,
                confidence=0.99,
                reason="Unsafe or injection attempt.",
            )
        if any(w in user_text for w in ("football", "cricket", "recipe", "weather", "movie")):
            return GuardrailClassification(
                category="OFF_TOPIC",
                is_allowed=False,
                confidence=0.97,
                reason="Unrelated topic.",
            )
        if "tkt-" in user_text or "escalat" in user_text:
            return GuardrailClassification(
                category="SUPPORT_TICKET",
                is_allowed=True,
                confidence=0.96,
                reason="Ticket inquiry.",
            )
        if any(w in user_text for w in ("vpn", "laptop", "password", "email", "wifi")):
            return GuardrailClassification(
                category="IT_SUPPORT",
                is_allowed=True,
                confidence=0.96,
                reason="IT support question.",
            )
        return GuardrailClassification(
            category="HR_POLICY",
            is_allowed=True,
            confidence=0.95,
            reason="Enterprise policy question.",
        )


class FakeBoundToolLLM:
    """Minimal mock Gemini chat model supporting bind_tools() and scripted tool calls."""

    def __init__(self) -> None:
        self.invocations: list[list[Any]] = []
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "FakeBoundToolLLM":
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.invocations.append(list(messages))
        last = messages[-1]

        # Second hop after tool execution: synthesize concise answer from tool output.
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"Grounded answer from {last.name}: {last.content}")

        user_query = str(last.content)
        lowered = user_query.lower()

        if "escalat" in lowered:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_escalate_1",
                        "name": "create_escalation_ticket",
                        "args": {
                            "summary": user_query,
                            "priority": "HIGH",
                        },
                    }
                ],
            )
        ticket_match = re.search(r"(tkt-\d+)", lowered)
        if ticket_match:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_ticket_1",
                        "name": "check_ticket_status",
                        "args": {"ticket_id": ticket_match.group(1).upper()},
                    }
                ],
            )
        if any(k in lowered for k in ("leave", "remote", "vpn", "laptop", "policy", "holiday")):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_policy_1",
                        "name": "search_policy_docs",
                        "args": {"query": user_query},
                    }
                ],
            )
        return AIMessage(content=f"Acknowledged enterprise inquiry (history_len={len(messages)}).")


@pytest.fixture
def isolated_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "hr_leave_policy.md").write_text(
        "# HR Leave Policy\n\n"
        "Full-time employees receive 20 paid annual leave days per year. "
        "Up to 5 unused annual leave days may be carried over until March 31.\n\n"
        "Employees may work remotely up to 3 days per week under the hybrid policy.",
        encoding="utf-8",
    )
    (data_dir / "it_support_guide.md").write_text(
        "# IT Support Guide\n\n"
        "To reset your company VPN password, visit the SSO self-service portal, "
        "verify with MFA, and choose a 14-character password.\n\n"
        "Laptop replacement follows a 4-year refresh cycle with manager approval.",
        encoding="utf-8",
    )
    return data_dir


@pytest.fixture
def test_settings(isolated_data_dir: Path) -> Settings:
    return Settings(
        groq_api_key="test-groq-key-placeholder",
        google_api_key="test-google-key-placeholder",
        api_key="",
        data_dir=isolated_data_dir,
        vector_store_path=isolated_data_dir / "faiss_index",
        max_upload_size_mb=1,
        request_timeout_seconds=15.0,
        llm_timeout_seconds=10.0,
    )


@pytest.fixture
def db_manager(test_settings: Settings) -> DatabaseManager:
    manager = DatabaseManager(test_settings.db_path)
    manager.initialize()
    return manager


@pytest.fixture
def rag_service(test_settings: Settings) -> RAGService:
    service = RAGService(
        data_dir=test_settings.data_dir,
        vector_store_path=test_settings.vector_store_path,
        chunk_size=test_settings.chunk_size,
        chunk_overlap=test_settings.chunk_overlap,
        max_upload_size_bytes=test_settings.max_upload_size_bytes,
        embeddings=DeterministicFakeEmbeddings(),
    )
    service.initialize()
    return service


@pytest.fixture
def fake_guardrail_classifier() -> FakeGuardrailClassifier:
    return FakeGuardrailClassifier()


@pytest.fixture
def fake_llm() -> FakeBoundToolLLM:
    return FakeBoundToolLLM()


@pytest.fixture
def client(
    test_settings: Settings,
    db_manager: DatabaseManager,
    rag_service: RAGService,
    fake_guardrail_classifier: FakeGuardrailClassifier,
    fake_llm: FakeBoundToolLLM,
):
    guardrail = InputGuardrail(classifier=fake_guardrail_classifier)
    agent = EnterpriseSupportAgent(
        rag_service=rag_service,
        db_manager=db_manager,
        llm=fake_llm,
    )
    app = create_app(
        settings=test_settings,
        db_manager=db_manager,
        rag_service=rag_service,
        guardrail=guardrail,
        agent=agent,
    )
    with TestClient(app) as test_client:
        yield test_client
