"""Tests for application initialization and GET /health endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.agent import EnterpriseSupportAgent
from app.config import Settings
from app.database import DatabaseManager
from app.guardrails import InputGuardrail
from app.main import create_app
from app.rag import RAGService
from tests.conftest import FakeBoundToolLLM, FakeGuardrailClassifier


def test_health_reports_healthy_components(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "healthy",
        "database": "connected",
        "vector_index": "ready",
        "groq_configured": True,
        "gemini_configured": True,
    }


def test_health_reports_degraded_when_embeddings_fail(tmp_path: Path) -> None:
    class FailingEmbeddings:
        def embed_documents(self, texts):
            raise RuntimeError("offline model download failure")

        def embed_query(self, text):
            raise RuntimeError("offline model download failure")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "policy.md").write_text("Annual leave policy text.", encoding="utf-8")

    settings = Settings(
        groq_api_key="",
        google_api_key="",
        data_dir=data_dir,
        vector_store_path=data_dir / "faiss_index",
    )
    db = DatabaseManager(settings.db_path)
    rag = RAGService(
        data_dir=settings.data_dir,
        vector_store_path=settings.vector_store_path,
        embeddings=FailingEmbeddings(),
    )
    app = create_app(
        settings=settings,
        db_manager=db,
        rag_service=rag,
        guardrail=InputGuardrail(classifier=FakeGuardrailClassifier()),
        agent=EnterpriseSupportAgent(rag_service=rag, db_manager=db, llm=FakeBoundToolLLM()),
    )

    with TestClient(app) as tc:
        res = tc.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "degraded"
        assert body["database"] == "connected"
        assert body["vector_index"] == "degraded"
        assert body["groq_configured"] is False
        assert body["gemini_configured"] is False


def test_health_stays_public_when_api_key_enabled(
    test_settings: Settings,
    db_manager: DatabaseManager,
    rag_service: RAGService,
    fake_guardrail_classifier: FakeGuardrailClassifier,
    fake_llm: FakeBoundToolLLM,
) -> None:
    protected_settings = test_settings.model_copy(update={"api_key": "super-secret-api-key"})
    app = create_app(
        settings=protected_settings,
        db_manager=db_manager,
        rag_service=rag_service,
        guardrail=InputGuardrail(classifier=fake_guardrail_classifier),
        agent=EnterpriseSupportAgent(rag_service=rag_service, db_manager=db_manager, llm=fake_llm),
    )
    with TestClient(app) as tc:
        assert tc.get("/health").status_code == 200
