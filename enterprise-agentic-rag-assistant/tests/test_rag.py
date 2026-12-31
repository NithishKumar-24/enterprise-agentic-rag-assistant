from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app import rag
from app.rag import RAGService


def test_source_files_only_returns_supported_non_hidden_documents(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    index_dir = data_dir / "faiss_index"
    index_dir.mkdir(parents=True)
    (data_dir / "policy.md").write_text("HR policy", encoding="utf-8")
    (data_dir / "guide.txt").write_text("IT guide", encoding="utf-8")
    (data_dir / "unsupported.csv").write_text("ignored", encoding="utf-8")
    (data_dir / ".private.md").write_text("ignored", encoding="utf-8")
    (index_dir / "metadata.md").write_text("not a knowledge source", encoding="utf-8")

    monkeypatch.setattr(
        rag,
        "settings",
        SimpleNamespace(data_dir=data_dir, faiss_index_dir=index_dir),
    )
    service = RAGService()

    assert [path.name for path in service._source_files()] == ["guide.txt", "policy.md"]


def test_ingest_rejects_unsupported_file_before_loading_ml_dependencies(tmp_path):
    service = RAGService()
    unsupported = tmp_path / "payload.exe"
    unsupported.write_bytes(b"not a document")

    with pytest.raises(ValueError, match="Unsupported file type"):
        service.ingest_path(unsupported)


def test_policy_search_returns_sources_and_page_metadata(monkeypatch):
    documents = [
        SimpleNamespace(
            metadata={"source": "policies/hr_leave_policy.md", "page": 2},
            page_content="Annual leave is available to eligible employees.",
        ),
        SimpleNamespace(
            metadata={"source": "it_support_guide.md"},
            page_content="Reset the VPN client before reconnecting.",
        ),
    ]
    requested = {}

    def fake_search(query: str, k: int):
        requested.update(query=query, k=k)
        return documents

    monkeypatch.setattr(rag.rag_service, "search", fake_search)
    result = rag.search_policy_docs("annual leave and VPN")

    assert requested == {"query": "annual leave and VPN", "k": 3}
    assert result["sources"] == ["hr_leave_policy.md", "it_support_guide.md"]
    assert result["results"][0]["page"] == 2
    assert result["results"][0]["source"] == "hr_leave_policy.md"
