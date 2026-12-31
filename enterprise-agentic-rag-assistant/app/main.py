"""FastAPI application exposing health, document ingestion, and chat endpoints."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app import agent, database, guardrails
from app.config import settings
from app.rag import ALLOWED_EXTENSIONS, rag_service
from app.schemas import ChatRequest, ChatResponse, HealthResponse, IngestResponse

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    database.initialize_database()
    try:
        chunks = rag_service.initialize()
        application.state.rag_error = None
        logger.info("Knowledge base ready with %s indexed chunks", chunks)
    except Exception as exc:
        # Keep health and non-RAG endpoints available; /health reports degraded state.
        application.state.rag_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Knowledge-base startup failed")
    yield


app = FastAPI(
    title=settings.app_name,
    description="Agentic enterprise HR and IT support using local RAG, LangGraph, Gemini, Groq, and SQLite.",
    version=settings.version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health() -> HealthResponse:
    indexed = rag_service.indexed
    index_status = "ready" if indexed else ("error" if rag_service.last_error else "not_ready")
    detail = rag_service.last_error or getattr(app.state, "rag_error", None)
    return HealthResponse(
        status="ok" if indexed else "degraded",
        vector_index=index_status,
        indexed_documents=rag_service.indexed_chunk_count,
        llm_mode="groq+gemini" if settings.groq_api_key and settings.google_api_key else (
            "groq-only" if settings.groq_api_key else ("gemini-only" if settings.google_api_key else "offline-fallback")
        ),
        detail=detail,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Knowledge Base"])
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    raw_name = (file.filename or "").replace("\\", "/")
    filename = Path(raw_name).name
    suffix = Path(filename).suffix.lower()
    if not filename or suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Only .pdf, .md, and .txt files are supported.")

    content = await file.read(settings.max_upload_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB upload limit.")

    upload_dir = settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"upload-{uuid.uuid4().hex[:8]}-{filename}"
    try:
        stored_path.write_bytes(content)
        chunks_added = await run_in_threadpool(rag_service.ingest_path, stored_path)
    except ValueError as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        logger.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail="Document could not be indexed. Check server logs.") from exc
    return IngestResponse(filename=filename, chunks_added=chunks_added, index_status="ready")


@app.post("/chat", response_model=ChatResponse, tags=["Assistant"])
async def chat(request: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    decision = await run_in_threadpool(guardrails.classify_query, request.query)
    if not decision.allowed:
        return ChatResponse(
            answer=(
                "I'm here to help with company HR policies, IT support, and support tickets. "
                "I can't assist with this request, but you can ask me about leave, remote work, "
                "VPN or laptop issues, or an existing support ticket."
            ),
            tools_used=[],
            sources=[],
            guardrail_triggered=True,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    result = await run_in_threadpool(agent.run_agent, request.query, request.session_id)
    return ChatResponse(
        answer=result.answer,
        tools_used=result.tools_used,
        sources=result.sources,
        guardrail_triggered=False,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    logger.exception("Unhandled API error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "An unexpected server error occurred."})
