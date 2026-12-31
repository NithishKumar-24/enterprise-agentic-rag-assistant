"""Local RAG pipeline built on HuggingFace CPU embeddings and FAISS."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any, Callable

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})
IGNORED_DIR_NAMES: frozenset[str] = frozenset({"faiss_index", "uploads", "__pycache__"})
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class RAGError(Exception):
    """Base exception for RAG pipeline failures."""


class InvalidFilenameError(RAGError):
    """Raised when an uploaded filename is empty or unsafe."""


class UnsupportedFileTypeError(RAGError):
    """Raised when an uploaded document uses an unsupported extension."""


class FileTooLargeError(RAGError):
    """Raised when an uploaded document exceeds the configured size limit."""


class EmptyDocumentError(RAGError):
    """Raised when a document yields no extractable text."""


class DocumentProcessingError(RAGError):
    """Raised when text extraction or indexing fails for a document."""


class RAGUnavailableError(RAGError):
    """Raised when the embedding model or FAISS index is unavailable."""


def sanitize_filename(raw_filename: str) -> str:
    """Sanitize a user-supplied filename and prevent path traversal."""
    if not raw_filename or "\x00" in raw_filename:
        raise InvalidFilenameError("Invalid filename.")

    normalized_separators = raw_filename.replace("\\", "/")
    basename = Path(normalized_separators).name.strip()
    if not basename or basename in {".", ".."} or basename.startswith("."):
        raise InvalidFilenameError("Invalid filename.")

    stem = Path(basename).stem
    suffix = Path(basename).suffix.lower()

    clean_stem = _SAFE_FILENAME_RE.sub("_", stem).strip("._-")
    if not clean_stem:
        raise InvalidFilenameError("Filename must contain alphanumeric characters.")

    if len(clean_stem) > 120:
        clean_stem = clean_stem[:120]

    return f"{clean_stem}{suffix}"


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a Markdown, TXT, or PDF file."""
    if not file_path.exists() or not file_path.is_file():
        raise DocumentProcessingError(f"Document not found: {file_path.name}")

    suffix = file_path.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix}'. Allowed types: .pdf, .md, .txt."
        )

    if suffix in {".md", ".txt"}:
        try:
            text = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(
                f"Document '{file_path.name}' must be valid UTF-8 text."
            ) from exc
        except OSError as exc:
            raise DocumentProcessingError(f"Failed to read '{file_path.name}'.") from exc
    else:
        try:
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                raise DocumentProcessingError(
                    f"Encrypted PDF files are not supported: '{file_path.name}'."
                )
            pages: list[str] = []
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(page_text)
            text = "\n\n".join(pages)
        except DocumentProcessingError:
            raise
        except (PdfReadError, Exception) as exc:
            raise DocumentProcessingError(
                f"Malformed or unreadable PDF document: '{file_path.name}'."
            ) from exc

    cleaned = text.strip()
    if not cleaned:
        raise EmptyDocumentError(f"Document '{file_path.name}' contains no readable text.")
    return cleaned


class RAGService:
    """Manages local embeddings, FAISS persistence, document ingestion, and retrieval."""

    def __init__(
        self,
        *,
        data_dir: Path | str,
        vector_store_path: Path | str,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_device: str = "cpu",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        max_upload_size_bytes: int = 10 * 1024 * 1024,
        embeddings: Any | None = None,
        vector_store_cls: Any | None = None,
        text_splitter_factory: Callable[[int, int], Any] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.uploads_dir = self.data_dir / "uploads"
        self.vector_store_path = Path(vector_store_path)
        self.embedding_model = embedding_model
        self.embedding_device = embedding_device
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_upload_size_bytes = max_upload_size_bytes

        self._embeddings = embeddings
        self._vector_store_cls = vector_store_cls
        self._text_splitter_factory = text_splitter_factory
        self._vector_store: Any | None = None
        self._lock = threading.RLock()

        self.status: str = "not_initialized"
        self.last_error: str | None = None

    def _get_vector_store_cls(self) -> Any:
        if self._vector_store_cls is not None:
            return self._vector_store_cls
        from langchain_community.vectorstores import FAISS

        return FAISS

    def _build_embeddings(self) -> Any:
        if self._embeddings is not None:
            return self._embeddings
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={"device": self.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _split_document(self, text: str, source_name: str) -> list[Any]:
        if self._text_splitter_factory is not None:
            splitter = self._text_splitter_factory(self.chunk_size, self.chunk_overlap)
        else:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

        from langchain_core.documents import Document

        raw_chunks = splitter.split_text(text)
        documents: list[Document] = []
        for idx, chunk in enumerate(raw_chunks):
            stripped = chunk.strip()
            if stripped:
                documents.append(
                    Document(
                        page_content=stripped,
                        metadata={"source": source_name, "chunk_index": idx},
                    )
                )
        if not documents:
            raise EmptyDocumentError(f"Document '{source_name}' produced no text chunks.")
        return documents

    def _index_exists(self) -> bool:
        return (
            (self.vector_store_path / "index.faiss").is_file()
            and (self.vector_store_path / "index.pkl").is_file()
        )

    def _discover_knowledge_base_files(self) -> list[Path]:
        """Collect supported knowledge-base files without touching DB or index artifacts."""
        candidates: list[Path] = []
        if self.data_dir.is_dir():
            for entry in sorted(self.data_dir.iterdir()):
                if entry.name.startswith(".") or entry.name in IGNORED_DIR_NAMES:
                    continue
                if entry.is_file() and entry.suffix.lower() in ALLOWED_EXTENSIONS:
                    candidates.append(entry)

        if self.uploads_dir.is_dir():
            for entry in sorted(self.uploads_dir.iterdir()):
                if entry.name.startswith("."):
                    continue
                if entry.is_file() and entry.suffix.lower() in ALLOWED_EXTENSIONS:
                    candidates.append(entry)
        return candidates

    def initialize(self) -> None:
        """Load an existing FAISS index or build one from knowledge-base documents."""
        with self._lock:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.uploads_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store_path.mkdir(parents=True, exist_ok=True)

            try:
                self._embeddings = self._build_embeddings()
                vs_cls = self._get_vector_store_cls()

                if self._index_exists():
                    # NOTE: Loading strictly self-generated local index files from
                    # server-controlled VECTOR_STORE_PATH (never user-supplied pickles).
                    self._vector_store = vs_cls.load_local(
                        str(self.vector_store_path),
                        self._embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    self.status = "ready"
                    self.last_error = None
                    logger.info(
                        "Loaded persisted FAISS index",
                        extra={"path": str(self.vector_store_path)},
                    )
                    return

                kb_files = self._discover_knowledge_base_files()
                all_chunks: list[Any] = []
                for path in kb_files:
                    try:
                        text = extract_text_from_file(path)
                        all_chunks.extend(self._split_document(text, path.name))
                    except RAGError as exc:
                        logger.warning(
                            "Skipped document during initial indexing",
                            extra={"file": path.name, "reason": str(exc)},
                        )

                if not all_chunks:
                    self._vector_store = None
                    self.status = "not_initialized"
                    self.last_error = "No readable knowledge-base documents found."
                    logger.warning("No readable documents found for initial FAISS index")
                    return

                self._vector_store = vs_cls.from_documents(all_chunks, self._embeddings)
                self._vector_store.save_local(str(self.vector_store_path))
                self.status = "ready"
                self.last_error = None
                logger.info(
                    "Built and saved initial FAISS index",
                    extra={
                        "documents": len(kb_files),
                        "chunks": len(all_chunks),
                        "path": str(self.vector_store_path),
                    },
                )
            except Exception as exc:
                self._vector_store = None
                self.status = "degraded"
                self.last_error = "Embedding model or FAISS index initialization failed."
                logger.error(
                    "RAG initialization failed; exposing degraded state",
                    extra={"error": str(exc)},
                )

    def ingest_upload(self, raw_filename: str, content: bytes) -> dict[str, Any]:
        """Validate, store, chunk, and incrementally index an uploaded document."""
        clean_name = sanitize_filename(raw_filename)
        suffix = Path(clean_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{suffix}'. Allowed types: .pdf, .md, .txt."
            )

        if not content:
            raise EmptyDocumentError("Uploaded file is empty.")
        if len(content) > self.max_upload_size_bytes:
            max_mb = round(self.max_upload_size_bytes / (1024 * 1024), 2)
            label = f"{int(max_mb)}" if max_mb.is_integer() else f"{max_mb}"
            raise FileTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {label} MB."
            )

        with self._lock:
            if self.status == "degraded" or self._embeddings is None:
                raise RAGUnavailableError(
                    "Vector index is currently degraded and unavailable for ingestion."
                )

            self.uploads_dir.mkdir(parents=True, exist_ok=True)
            resolved_dir = self.uploads_dir.resolve()
            target_path = (self.uploads_dir / clean_name).resolve()
            if target_path.parent != resolved_dir:
                raise InvalidFilenameError("Invalid target path.")

            had_existing_file = target_path.exists()
            previous_bytes = target_path.read_bytes() if had_existing_file else None

            try:
                target_path.write_bytes(content)
                text = extract_text_from_file(target_path)
                chunks = self._split_document(text, clean_name)
                vs_cls = self._get_vector_store_cls()

                if self._vector_store is None:
                    self._vector_store = vs_cls.from_documents(chunks, self._embeddings)
                else:
                    self._vector_store.add_documents(chunks)

                self.vector_store_path.mkdir(parents=True, exist_ok=True)
                self._vector_store.save_local(str(self.vector_store_path))
                self.status = "ready"
                self.last_error = None
            except RAGError:
                self._restore_or_cleanup_file(target_path, had_existing_file, previous_bytes)
                raise
            except Exception as exc:
                self._restore_or_cleanup_file(target_path, had_existing_file, previous_bytes)
                logger.error(
                    "Failed to index uploaded document",
                    extra={"file": clean_name, "error": str(exc)},
                )
                raise DocumentProcessingError(
                    f"Failed to index document '{clean_name}'."
                ) from exc

            logger.info(
                "Successfully ingested document",
                extra={"file": clean_name, "chunks_created": len(chunks)},
            )
            return {
                "filename": clean_name,
                "chunks_created": len(chunks),
                "status": "success",
            }

    @staticmethod
    def _restore_or_cleanup_file(
        path: Path, had_existing: bool, previous_bytes: bytes | None
    ) -> None:
        try:
            if had_existing and previous_bytes is not None:
                path.write_bytes(previous_bytes)
            elif path.exists():
                path.unlink()
        except OSError:
            pass

    def similarity_search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Retrieve the top-k most relevant document chunks with source metadata."""
        clean_query = query.strip()
        if not clean_query:
            return []

        with self._lock:
            if self.status == "degraded" or self._vector_store is None:
                raise RAGUnavailableError("Vector index is currently unavailable.")

            if hasattr(self._vector_store, "similarity_search_with_score"):
                pairs = self._vector_store.similarity_search_with_score(clean_query, k=k)
            else:
                docs = self._vector_store.similarity_search(clean_query, k=k)
                pairs = [(doc, None) for doc in docs]

        results: list[dict[str, Any]] = []
        for doc, score in pairs:
            metadata = dict(getattr(doc, "metadata", {}) or {})
            source = str(metadata.get("source", "unknown"))
            chunk_index = metadata.get("chunk_index", 0)
            content = str(getattr(doc, "page_content", "")).strip()
            if not content:
                continue
            item: dict[str, Any] = {
                "source": source,
                "chunk_index": chunk_index,
                "content": content,
            }
            if score is not None:
                item["score"] = round(float(score), 4)
            results.append(item)
        return results

    def get_health_status(self) -> str:
        """Return actual vector index health status."""
        with self._lock:
            if self.status == "ready" and self._vector_store is not None:
                return "ready"
            if self.status == "degraded":
                return "degraded"
            return "not_initialized"
