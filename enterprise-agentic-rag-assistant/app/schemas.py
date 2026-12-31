"""Typed API request and response models."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128, examples=["employee-session-001"])
    query: str = Field(min_length=2, max_length=8_000, examples=["How do I reset my VPN?"])

    @field_validator("session_id", "query")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("This field cannot be blank.")
        return cleaned


class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    guardrail_triggered: bool = False
    latency_ms: float = Field(ge=0)


class HealthResponse(BaseModel):
    status: str
    vector_index: str
    indexed_documents: int
    llm_mode: str
    detail: str | None = None


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int
    index_status: str
