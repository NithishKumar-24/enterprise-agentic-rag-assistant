"""LangGraph tools for policy search, ticket lookup, and escalation creation."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.tools import tool

from app.database import DatabaseManager
from app.rag import RAGService, RAGUnavailableError

logger = logging.getLogger(__name__)


def create_agent_tools(
    rag_service: RAGService,
    db_manager: DatabaseManager,
    *,
    top_k: int = 3,
) -> list[Any]:
    """Create the three primary enterprise support tools with injected services."""

    @tool
    def search_policy_docs(query: str) -> str:
        """Search company HR policy and IT support documents in local FAISS index.

        Returns the top relevant document chunks along with their source filenames.
        Use this tool for policy, leave, remote work, VPN, laptop, email, software,
        hardware, or troubleshooting questions.
        """
        clean_query = query.strip()
        if not clean_query:
            return json.dumps(
                {
                    "status": "no_results",
                    "query": "",
                    "results": [],
                    "sources": [],
                    "message": "Search query was empty.",
                }
            )

        try:
            chunks = rag_service.similarity_search(clean_query, k=top_k)
        except RAGUnavailableError:
            return json.dumps(
                {
                    "status": "unavailable",
                    "query": clean_query,
                    "results": [],
                    "sources": [],
                    "message": "The policy knowledge index is currently unavailable.",
                }
            )
        except Exception as exc:
            logger.error("Policy search tool failed", extra={"error_type": type(exc).__name__})
            return json.dumps(
                {
                    "status": "error",
                    "query": clean_query,
                    "results": [],
                    "sources": [],
                    "message": "Failed to retrieve policy documentation.",
                }
            )

        if not chunks:
            return json.dumps(
                {
                    "status": "no_results",
                    "query": clean_query,
                    "results": [],
                    "sources": [],
                    "message": "No relevant policy documents were found.",
                }
            )

        sources = list(dict.fromkeys(item["source"] for item in chunks if item.get("source")))
        return json.dumps(
            {
                "status": "found",
                "query": clean_query,
                "results": chunks,
                "sources": sources,
            },
            ensure_ascii=False,
        )

    @tool
    def check_ticket_status(ticket_id: str) -> str:
        """Look up an existing support ticket in SQLite by its ticket ID (e.g., TKT-101).

        Returns ticket details including employee name, issue, status, assigned team,
        and last updated timestamp. Never fabricate ticket information if not found.
        """
        normalized_id = ticket_id.strip().upper()
        try:
            record = db_manager.get_ticket(normalized_id)
        except Exception as exc:
            logger.error("Ticket lookup tool failed", extra={"error_type": type(exc).__name__})
            return json.dumps(
                {
                    "status": "error",
                    "ticket_id": normalized_id,
                    "message": "Unable to query support ticket database right now.",
                }
            )

        if record is None:
            return json.dumps(
                {
                    "status": "not_found",
                    "ticket_id": normalized_id,
                    "message": f"No support ticket was found for ID '{normalized_id}'.",
                }
            )

        return json.dumps({"status": "found", "ticket": record}, ensure_ascii=False)

    @tool
    def create_escalation_ticket(summary: str, priority: str) -> str:
        """Create an escalation ticket in SQLite.

        Call this tool ONLY when the user explicitly asks to escalate an issue or
        clearly authorizes escalation in the conversation.
        Accepted priority values: LOW, MEDIUM, HIGH, CRITICAL.
        """
        try:
            record, created_new = db_manager.create_escalation(
                summary=summary,
                priority=priority,
                prevent_duplicates=True,
            )
        except ValueError as exc:
            return json.dumps({"status": "invalid_input", "message": str(exc)})
        except Exception as exc:
            logger.error(
                "Escalation creation tool failed", extra={"error_type": type(exc).__name__}
            )
            return json.dumps(
                {
                    "status": "error",
                    "message": "Failed to persist escalation ticket in the database.",
                }
            )

        if not created_new:
            return json.dumps(
                {
                    "status": "already_exists",
                    "duplicate_prevented": True,
                    "escalation": record,
                    "message": (
                        f"An open escalation ({record['escalation_id']}) with the same "
                        "summary and priority already exists."
                    ),
                },
                ensure_ascii=False,
            )

        return json.dumps(
            {
                "status": "created",
                "duplicate_prevented": False,
                "escalation": record,
            },
            ensure_ascii=False,
        )

    return [search_policy_docs, check_ticket_status, create_escalation_ticket]
