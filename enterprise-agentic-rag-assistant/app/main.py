"""FastAPI entrypoint for the Enterprise Support & Policy AI Agent."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.agent import AgentUnavailableError, EnterpriseSupportAgent
from app.config import Settings, load_settings
from app.database import DatabaseManager
from app.guardrails import GuardrailUnavailableError, InputGuardrail
from app.logging_config import configure_logging
from app.models import ChatRequest, ChatResponse, HealthResponse, IngestResponse
from app.rag import (
    DocumentProcessingError,
    EmptyDocumentError,
    FileTooLargeError,
    InvalidFilenameError,
    RAGService,
    RAGUnavailableError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks


def _verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Enforce optional API key protection on protected endpoints."""
    settings: Settings = request.app.state.settings
    if not settings.api_key_enabled:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key.strip(), settings.api_key.strip()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an UploadFile incrementally and abort early if it exceeds max_bytes."""
    buffer = bytearray()
    while True:
        chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            max_mb = round(max_bytes / (1024 * 1024), 2)
            label = f"{int(max_mb)}" if max_mb.is_integer() else f"{max_mb}"
            raise FileTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {label} MB."
            )
    return bytes(buffer)


def create_app(
    *,
    settings: Settings | None = None,
    db_manager: DatabaseManager | None = None,
    rag_service: RAGService | None = None,
    guardrail: InputGuardrail | None = None,
    agent: EnterpriseSupportAgent | None = None,
) -> FastAPI:
    """Application factory supporting isolated dependency injection for tests."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        cfg = settings if settings is not None else load_settings()
        configure_logging(level=cfg.log_level, secrets=cfg.secret_values())

        db = db_manager if db_manager is not None else DatabaseManager(cfg.db_path)
        try:
            db.initialize()
        except Exception as exc:
            logger.error("Startup database initialization failed", extra={"error": str(exc)})

        rag = (
            rag_service
            if rag_service is not None
            else RAGService(
                data_dir=cfg.data_dir,
                vector_store_path=cfg.vector_store_path,
                embedding_model=cfg.embedding_model,
                embedding_device=cfg.embedding_device,
                chunk_size=cfg.chunk_size,
                chunk_overlap=cfg.chunk_overlap,
                max_upload_size_bytes=cfg.max_upload_size_bytes,
            )
        )
        if rag.get_health_status() == "not_initialized":
            await asyncio.to_thread(rag.initialize)

        active_guardrail = (
            guardrail
            if guardrail is not None
            else InputGuardrail(
                api_key=cfg.groq_api_key,
                model=cfg.groq_model,
                timeout_seconds=cfg.llm_timeout_seconds,
            )
        )

        active_agent = (
            agent
            if agent is not None
            else EnterpriseSupportAgent(
                rag_service=rag,
                db_manager=db,
                api_key=cfg.google_api_key,
                model=cfg.gemini_model,
                timeout_seconds=cfg.llm_timeout_seconds,
                top_k=cfg.top_k_results,
            )
        )

        application.state.settings = cfg
        application.state.db = db
        application.state.rag = rag
        application.state.guardrail = active_guardrail
        application.state.agent = active_agent

        logger.info(
            "Application startup complete",
            extra={
                "vector_index": rag.get_health_status(),
                "groq_configured": cfg.groq_configured,
                "gemini_configured": cfg.gemini_configured,
                "api_key_enabled": cfg.api_key_enabled,
            },
        )
        yield
        logger.info("Application shutdown complete")

    application = FastAPI(
        title="Enterprise Support & Policy AI Agent",
        description=(
            "Agentic RAG assistant combining Groq input guardrails, Gemini + LangGraph "
            "tool calling, local FAISS vector search, and SQLite ticket management."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            },
        )
        return response

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled server exception",
            extra={"path": request.url.path, "error_type": type(exc).__name__},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    async def health_check(request: Request) -> HealthResponse:
        """Report live component health without requiring API key authentication."""
        cfg: Settings = request.app.state.settings
        db: DatabaseManager = request.app.state.db
        rag: RAGService = request.app.state.rag

        db_ok, db_state = await asyncio.to_thread(db.check_health)
        vector_state = rag.get_health_status()
        overall = "healthy" if (db_ok and vector_state == "ready") else "degraded"

        return HealthResponse(
            status=overall,
            database=db_state,
            vector_index=vector_state,
            groq_configured=cfg.groq_configured,
            gemini_configured=cfg.gemini_configured,
        )

    @application.post(
        "/ingest",
        response_model=IngestResponse,
        tags=["Knowledge Base"],
        dependencies=[Depends(_verify_api_key)],
    )
    async def ingest_document(
        request: Request,
        file: UploadFile = File(..., description="PDF, Markdown (.md), or TXT document."),
    ) -> IngestResponse:
        """Validate, chunk, embed locally, and incrementally add a document to FAISS."""
        cfg: Settings = request.app.state.settings
        rag: RAGService = request.app.state.rag

        try:
            content = await _read_upload_with_limit(file, cfg.max_upload_size_bytes)
            result = await asyncio.wait_for(
                asyncio.to_thread(rag.ingest_upload, file.filename or "", content),
                timeout=cfg.request_timeout_seconds,
            )
            return IngestResponse(**result)
        except FileTooLargeError as exc:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=str(exc))
        except UnsupportedFileTypeError as exc:
            raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc))
        except (InvalidFilenameError, EmptyDocumentError, DocumentProcessingError) as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        except RAGUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Document ingestion timed out.",
            )
        finally:
            await file.close()

    @application.post(
        "/chat",
        response_model=ChatResponse,
        tags=["Assistant"],
        dependencies=[Depends(_verify_api_key)],
    )
    async def chat(request: Request, payload: ChatRequest) -> ChatResponse:
        """Screen input via Groq guardrails, then execute the Gemini LangGraph agent."""
        cfg: Settings = request.app.state.settings
        active_guardrail: InputGuardrail = request.app.state.guardrail
        active_agent: EnterpriseSupportAgent = request.app.state.agent

        if len(payload.query) > cfg.max_query_length:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"query must not exceed {cfg.max_query_length} characters.",
            )

        start = time.perf_counter()
        try:
            decision = await asyncio.wait_for(
                asyncio.to_thread(active_guardrail.evaluate, payload.query),
                timeout=cfg.request_timeout_seconds,
            )
        except GuardrailUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Request screening timed out.",
            )

        if not decision.allowed:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return ChatResponse(
                answer=decision.refusal_message
                or "I cannot assist with that request.",
                tools_used=[],
                sources=[],
                guardrail_triggered=True,
                latency_ms=latency_ms,
            )

        remaining_timeout = max(5.0, cfg.request_timeout_seconds - (time.perf_counter() - start))
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(active_agent.invoke, payload.session_id, payload.query),
                timeout=remaining_timeout,
            )
        except AgentUnavailableError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="AI agent execution timed out.",
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        return ChatResponse(
            answer=result.answer,
            tools_used=result.tools_used,
            sources=result.sources,
            guardrail_triggered=False,
            latency_ms=latency_ms,
        )

    return application


app = create_app()
