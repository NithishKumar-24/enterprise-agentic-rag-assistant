"""Tests for document upload validation, path safety, and FAISS retrieval."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.agent import EnterpriseSupportAgent
from app.config import Settings
from app.database import DatabaseManager
from app.guardrails import InputGuardrail
from app.main import create_app
from app.rag import RAGService, sanitize_filename
from tests.conftest import FakeBoundToolLLM, FakeGuardrailClassifier, build_minimal_pdf


def test_markdown_upload_and_incremental_faiss_retrieval(
    client: TestClient,
    rag_service: RAGService,
) -> None:
    md_content = b"# Travel Policy\n\nDomestic meal reimbursement cap is 75 USD per day."
    response = client.post(
        "/ingest",
        files={"file": ("travel_policy.md", md_content, "text/markdown")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "travel_policy.md"
    assert body["chunks_created"] >= 1
    assert body["status"] == "success"

    # Existing HR policy remains searchable alongside newly ingested document.
    hr_hits = rag_service.similarity_search("annual leave days carried over", k=3)
    assert len(hr_hits) <= 3
    assert any(hit["source"] == "hr_leave_policy.md" for hit in hr_hits)

    travel_hits = rag_service.similarity_search("domestic meal reimbursement cap", k=3)
    assert any(hit["source"] == "travel_policy.md" for hit in travel_hits)


def test_txt_upload(client: TestClient) -> None:
    txt_content = b"Office badge replacement requests are handled at Reception Desk B."
    response = client.post(
        "/ingest",
        files={"file": ("badge_guide.txt", txt_content, "text/plain")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "badge_guide.txt"
    assert body["chunks_created"] >= 1
    assert body["status"] == "success"


def test_pdf_upload(client: TestClient, rag_service: RAGService) -> None:
    pdf_bytes = build_minimal_pdf("Security handbook states MFA tokens expire every 60 seconds.")
    response = client.post(
        "/ingest",
        files={"file": ("security_handbook.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "security_handbook.pdf"
    assert body["chunks_created"] >= 1
    assert body["status"] == "success"

    hits = rag_service.similarity_search("MFA tokens expire seconds", k=3)
    assert any(hit["source"] == "security_handbook.pdf" for hit in hits)


def test_invalid_file_extension_rejected(client: TestClient) -> None:
    response = client.post(
        "/ingest",
        files={"file": ("script.exe", b"binary-data", "application/octet-stream")},
    )
    assert response.status_code == 415


def test_empty_document_rejected(client: TestClient) -> None:
    response = client.post(
        "/ingest",
        files={"file": ("empty.txt", b"   \n\t  ", "text/plain")},
    )
    assert response.status_code == 400


def test_malformed_pdf_rejected(client: TestClient) -> None:
    response = client.post(
        "/ingest",
        files={"file": ("broken.pdf", b"%PDF-not-valid-content", "application/pdf")},
    )
    assert response.status_code == 400


def test_oversized_upload_rejected(client: TestClient) -> None:
    oversized = b"A" * (1024 * 1024 + 10)  # test_settings configures max_upload_size_mb=1
    response = client.post(
        "/ingest",
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert response.status_code == 413


def test_path_traversal_filename_sanitized(
    client: TestClient,
    test_settings: Settings,
) -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    response = client.post(
        "/ingest",
        files={"file": ("../../evil_note.txt", b"Safe harmless text content.", "text/plain")},
    )
    assert response.status_code == 200
    assert response.json()["filename"] == "evil_note.txt"
    assert (test_settings.uploads_dir / "evil_note.txt").is_file()
    assert not (Path(test_settings.data_dir).parent / "evil_note.txt").exists()


def test_auto_index_skips_database_and_index_files(rag_service: RAGService) -> None:
    rag_service.initialize()
    discovered = {p.name for p in rag_service._discover_knowledge_base_files()}
    assert "support.db" not in discovered
    assert "faiss_index" not in discovered
    assert "hr_leave_policy.md" in discovered
    assert "it_support_guide.md" in discovered


def test_ingest_requires_api_key_when_configured(
    test_settings: Settings,
    db_manager: DatabaseManager,
    rag_service: RAGService,
    fake_guardrail_classifier: FakeGuardrailClassifier,
    fake_llm: FakeBoundToolLLM,
) -> None:
    protected = test_settings.model_copy(update={"api_key": "secret-token-123"})
    app = create_app(
        settings=protected,
        db_manager=db_manager,
        rag_service=rag_service,
        guardrail=InputGuardrail(classifier=fake_guardrail_classifier),
        agent=EnterpriseSupportAgent(rag_service=rag_service, db_manager=db_manager, llm=fake_llm),
    )
    with TestClient(app) as tc:
        unauth = tc.post(
            "/ingest",
            files={"file": ("doc.txt", b"Authorized policy info.", "text/plain")},
        )
        assert unauth.status_code == 401

        auth = tc.post(
            "/ingest",
            headers={"X-API-Key": "secret-token-123"},
            files={"file": ("doc.txt", b"Authorized policy info.", "text/plain")},
        )
        assert auth.status_code == 200
