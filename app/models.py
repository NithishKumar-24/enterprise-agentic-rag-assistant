"""Pydantic request, response, and domain schemas."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

GuardrailCategory = Literal[
    "ENTERPRISE_SUPPORT",
    "HR_POLICY",
    "IT_SUPPORT",
    "SUPPORT_TICKET",
    "OFF_TOPIC",
    "UNSAFE",
]

ALLOWED_GUARDRAIL_CATEGORIES: frozenset[str] = frozenset(
    {"ENTERPRISE_SUPPORT", "HR_POLICY", "IT_SUPPORT", "SUPPORT_TICKET"}
)

EscalationPriority = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class HealthResponse(BaseModel):
    """Response model for GET /health."""

    status: Literal["healthy", "degraded"]
    database: Literal["connected", "error"]
    vector_index: Literal["ready", "degraded", "not_initialized"]
    groq_configured: bool
    gemini_configured: bool


class IngestResponse(BaseModel):
    """Response model for POST /ingest."""

    filename: str
    chunks_created: int = Field(ge=1)
    status: Literal["success"] = "success"


class ChatRequest(BaseModel):
    """Request model for POST /chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Client session identifier mapped to LangGraph thread_id.",
    )
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Employee support question or command.",
    )

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        if not SESSION_ID_PATTERN.match(value):
            raise ValueError(
                "session_id must contain only letters, digits, '.', '_' or '-' (1-128 chars)."
            )
        return value

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("query must not be empty.")
        return value.strip()


class ChatResponse(BaseModel):
    """Response model for POST /chat."""

    answer: str
    tools_used: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    guardrail_triggered: bool = False
    latency_ms: int = Field(ge=0)


class GuardrailClassification(BaseModel):
    """Structured output schema returned by the Groq input guardrail classifier."""

    category: GuardrailCategory
    is_allowed: bool
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=300)


class GuardrailDecision(BaseModel):
    """Final guardrail policy decision enforced before calling the agent."""

    allowed: bool
    category: GuardrailCategory
    guardrail_triggered: bool
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    refusal_message: str | None = None
    reason: str = ""


class TicketRecord(BaseModel):
    """Domain representation of a support ticket row."""

    ticket_id: str
    employee_name: str
    issue: str
    status: str
    assigned_team: str
    updated_at: str


class EscalationRecord(BaseModel):
    """Domain representation of an escalation ticket row."""

    escalation_id: str
    summary: str
    priority: EscalationPriority
    status: str
    created_at: str
