"""Local document ingestion and FAISS retrieval using MiniLM embeddings.

Heavy LangChain/FAISS modules are imported lazily so the API can start, report
health, and run its unit tests even when optional ML packages are not installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

from app.config import settings

logger = logging.getLogger(__name__)
ALLOWED_EXTENSIONS = {".md", ".txt", ".pdf"}


class RAGService:
    def __init__(self) -> None:
        self._vector_store: Any | None = None
        self._embeddings: Any | None = None
        self._faiss_class: Any | None = None
        self._document_class: Any | None = None
        self._chunker: Any | None = None
        self._last_error: str | None = None

    @property
    def index_exists(self) -> bool:
        return (settings.faiss_index_dir / "index.faiss").is_file() and (
            settings.faiss_index_dir / "index.pkl"
        ).is_file()

    @property
    def indexed(self) -> bool:
        return self._vector_store is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def indexed_chunk_count(self) -> int:
        if self._vector_store is None:
            return 0
        return int(self._vector_store.index.ntotal)

    def _load_rag_dependencies(self) -> None:
        if self._faiss_class is not None:
            return
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_core.documents import Document
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise RuntimeError(
                "RAG dependencies are unavailable. Install requirements.txt to enable FAISS retrieval."
            ) from exc
        self._faiss_class = FAISS
        self._document_class = Document
        self._chunker = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            add_start_index=True,
        )

    def _get_embeddings(self):
        self._load_rag_dependencies()
        if self._embeddings is None:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError as exc:
                raise RuntimeError(
                    "Hugging Face embedding dependencies are unavailable. Install requirements.txt."
                ) from exc
            self._embeddings = HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        return self._embeddings

    def _documents_from_path(self, path: Path) -> list[Any]:
        self._load_rag_dependencies()
        suffix = path.suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {suffix or 'no extension'}.")

        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            documents = [
                self._document_class(
                    page_content=page.extract_text() or "",
                    metadata={"source": path.name, "page": page_number},
                )
                for page_number, page in enumerate(reader.pages, start=1)
            ]
            return [document for document in documents if document.page_content.strip()]

        text = path.read_text(encoding="utf-8", errors="replace")
        return (
            [self._document_class(page_content=text, metadata={"source": path.name})]
            if text.strip()
            else []
        )

    def _split(self, documents: Iterable[Any]) -> list[Any]:
        self._load_rag_dependencies()
        return self._chunker.split_documents(list(documents))

    def _source_files(self) -> list[Path]:
        data_dir = settings.data_dir
        index_dir = settings.faiss_index_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for path in data_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            if index_dir == path or index_dir in path.parents:
                continue
            if any(part.startswith(".") for part in path.relative_to(data_dir).parts):
                continue
            paths.append(path)
        return sorted(paths)

    def initialize(self) -> int:
        """Load the persisted index or create it from supported files in data/."""
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.faiss_index_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            embeddings = self._get_embeddings()
            if self.index_exists:
                self._vector_store = self._faiss_class.load_local(
                    str(settings.faiss_index_dir),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
                self._last_error = None
                return self.indexed_chunk_count

            chunks: list[Any] = []
            for path in self._source_files():
                chunks.extend(self._split(self._documents_from_path(path)))

            if not chunks:
                self._vector_store = None
                self._last_error = "No supported documents found to build the vector index."
                return 0

            self._vector_store = self._faiss_class.from_documents(chunks, embeddings)
            settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
            self._vector_store.save_local(str(settings.faiss_index_dir))
            self._last_error = None
            logger.info(
                "Built FAISS index with %d chunks from %d source files",
                len(chunks),
                len(self._source_files()),
            )
            return len(chunks)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("FAISS initialization failed")
            raise

    def ingest_path(self, path: Path) -> int:
        """Index an uploaded source document and persist the updated FAISS store."""
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix or 'no extension'}.")
        documents = self._documents_from_path(path)
        chunks = self._split(documents)
        if not chunks:
            raise ValueError("The uploaded file contains no extractable text.")

        had_persisted_index = self.index_exists
        if self._vector_store is None:
            # When building the first index, initialize() already sees the uploaded
            # file in data/; do not add the same chunks a second time.
            self.initialize()
            if not had_persisted_index and self._vector_store is not None:
                return len(chunks)

        if self._vector_store is None:
            self._vector_store = self._faiss_class.from_documents(chunks, self._get_embeddings())
        else:
            self._vector_store.add_documents(chunks)
        settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
        self._vector_store.save_local(str(settings.faiss_index_dir))
        self._last_error = None
        return len(chunks)

    def search(self, query: str, k: int = 3) -> list[Any]:
        if not query.strip():
            return []
        if self._vector_store is None:
            self.initialize()
        if self._vector_store is None:
            return []
        return self._vector_store.similarity_search(query, k=k)


rag_service = RAGService()


def search_policy_docs(query: str) -> dict[str, object]:
    """Retrieve the top three policy chunks and their source filenames."""
    documents = rag_service.search(query, k=3)
    return {
        "results": [
            {
                "source": Path(str(document.metadata.get("source", "unknown"))).name,
                "page": document.metadata.get("page"),
                "content": document.page_content,
            }
            for document in documents
        ],
        "sources": sorted(
            {Path(str(document.metadata.get("source", "unknown"))).name for document in documents}
        ),
    }
