# Enterprise Support & Policy AI Agent

An end-to-end **Agentic RAG** backend service that lets employees query company HR policies, troubleshoot IT issues, inspect live support tickets, and create authorized escalations through natural language.

Built with **FastAPI**, **LangGraph**, **Groq (`llama-3.1-8b-instant`)**, **Google Gemini (`gemini-2.5-flash`)**, **FAISS (CPU)**, **HuggingFace local embeddings (`all-MiniLM-L6-v2`)**, and **SQLite (WAL mode)**.

> **Disclaimer:** The included HR policy (`data/hr_leave_policy.md`), IT support guide (`data/it_support_guide.md`), and seeded ticket records (`TKT-101`–`TKT-105`) are **fictional demonstration data** for engineering showcase and testing purposes — not real legal guidance or company-specific policies.

---

## 1. Problem Statement

Enterprise employees routinely bounce between static PDF policy handbooks, sprawling IT runbooks, and ticketing portals to answer simple questions (*"How many annual leave days do I have?"*, *"How do I reset my VPN?"*, *"What is the status of TKT-101?"*). Naive single-LLM chatbots suffer from three production risks:

1. **Unchecked off-topic or adversarial prompts** waste expensive reasoning quota and risk prompt injection.
2. **Hallucinated policies or fabricated ticket statuses** erode trust and violate compliance expectations.
3. **Uncontrolled side effects** can accidentally spam escalations without explicit user authorization.

This project solves those challenges with a **dual-LLM, fail-closed, tool-grounded architecture**.

---

## 2. Key Features

- **Fail-Closed Input Guardrails (Groq):** Structured Pydantic classification via `llama-3.1-8b-instant` screens every incoming query **before** Gemini or any tool runs, blocking off-topic requests, unsafe content, and prompt injection attempts.
- **Explicit LangGraph Tool-Calling Agent (Gemini):** A custom `StateGraph` (`agent → tools → agent`) powered by `gemini-2.5-flash` with `MemorySaver` session threading (`thread_id = session_id`).
- **Local CPU RAG Pipeline (FAISS + MiniLM):** `sentence-transformers/all-MiniLM-L6-v2` runs completely locally with zero cloud embedding quota consumption, supporting Markdown, TXT, and PDF ingestion with incremental indexing.
- **Transactional SQLite Ticket Store:** Parameterised queries, WAL mode, secondary indexes, idempotent seeding (`TKT-101`–`TKT-105`), atomic `ESC-000001` escalation sequencing, and duplicate-escalation prevention.
- **Production REST API:** FastAPI with Pydantic v2 validation, streaming upload size checks, filename sanitization, path traversal protection, optional constant-time `X-API-Key` authentication, request timeouts, structured JSON logging with secret redaction, and automatic Swagger UI.
- **Automated Testing & CI:** Pytest + HTTPX test suite runs completely offline without live Groq/Gemini API keys, paired with a GitHub Actions workflow and non-root Docker packaging.

---

## 3. Architecture

```text
             EMPLOYEE
                 |
                 v
            FASTAPI
                 |
                 v
          INPUT GUARDRAIL
               GROQ
                 |
          Query Classification
                 |
         +-------+-------+
         |               |
      BLOCKED          ALLOWED
         |               |
         v               v
      REFUSAL       LANGGRAPH AGENT
                       GEMINI
                         |
                TOOL SELECTION
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      POLICY RAG     TICKET LOOKUP   ESCALATION
          |              |              |
          v              v              v
       FAISS           SQLITE         SQLITE
          |
          v
     SOURCE CHUNKS
          |
          v
    FINAL RESPONSE
          |
          v
         USER
```

### Dual-LLM Architecture & Why It Matters

| Layer | Model | Role | Why Split? |
| :--- | :--- | :--- | :--- |
| **Input Guardrail** | Groq `llama-3.1-8b-instant` | Fast, structured intent & safety classification | Ultra-low latency screening prevents off-topic/malicious prompts from ever reaching tools or the reasoning model. |
| **Reasoning & Tool Orchestration** | Gemini `gemini-2.5-flash` | Multi-turn conversation, tool calling, grounded synthesis | Strong reasoning and native tool calling combine policy chunks and SQLite records into accurate answers. |

### Groq Guardrail Workflow

Every `POST /chat` request passes through `app/guardrails.py` first:

1. User input is stripped and delimiter-hardened (`<` / `>` escaped inside `<user_query>...</user_query>`).
2. `ChatGroq` invokes `.with_structured_output(GuardrailClassification)` to classify into:
   - **Allowed:** `ENTERPRISE_SUPPORT`, `HR_POLICY`, `IT_SUPPORT`, `SUPPORT_TICKET`
   - **Blocked:** `OFF_TOPIC`, `UNSAFE` (includes hacking/malware and prompt-injection/jailbreak attempts)
3. **Python-side allowlist enforcement** guarantees `allowed = (category in ALLOWED_GUARDRAIL_CATEGORIES) and is_allowed` — never trusting the LLM boolean alone.
4. **Fail-closed safety:** Missing API keys, timeouts, provider outages, or malformed structured outputs raise `GuardrailUnavailableError` (HTTP `503`) rather than letting an unverified query pass through.

### LangGraph Agent & Session Memory

Implemented in `app/agent.py` using an explicit `StateGraph(AgentState)`:

- `START → agent → (tools_condition) → tools → agent → END`
- `SystemMessage` is injected dynamically inside `call_model` so system instructions are never duplicated in persisted chat history.
- `session_id` maps directly to `config={"configurable": {"thread_id": session_id}}` with `recursion_limit=8`.
- **Per-turn metadata tracking:** Snapshotting prior message count before `graph.invoke(...)` ensures `tools_used` and `sources` reflect **strictly the current request**, never leaking tools/sources from earlier turns in the same session.
- **Persistence Note:** `MemorySaver` stores conversation checkpoints **in process memory only**. Conversational history is preserved across requests within the same running server instance, and is **not durable across application restarts** or multi-worker deployments.

### Three Primary Agent Tools

Defined in `app/tools.py` via dependency-injected factory `create_agent_tools`:

1. **`search_policy_docs(query: str)`** — Searches the local FAISS index for the top 3 relevant document chunks, returning JSON containing `source` filename, `chunk_index`, similarity `score`, and `content`.
2. **`check_ticket_status(ticket_id: str)`** — Validates and queries SQLite using parameterised SQL, returning `ticket_id`, `employee_name`, `issue`, `status`, `assigned_team`, and `updated_at`, or an explicit `not_found` status.
3. **`create_escalation_ticket(summary: str, priority: str)`** — Validates summary length and priority (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), checks for existing duplicate open escalations, atomically generates IDs like `ESC-000001`, and returns SQLite confirmation.

---

## 4. Technology Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, python-dotenv, python-multipart
- **Agent Framework:** LangGraph, LangChain Core, LangChain Community, LangChain Text Splitters
- **LLM Providers:** Groq (`llama-3.1-8b-instant`), Google Gemini (`gemini-2.5-flash`)
- **Vector Search & Embeddings:** FAISS CPU (`faiss-cpu`), HuggingFace Embeddings (`langchain-huggingface`), `sentence-transformers/all-MiniLM-L6-v2`
- **Document Processing:** PyPDF (`pypdf`)
- **Database:** SQLite3 (WAL mode, explicit transactions, parameterised SQL, secondary indexes)
- **Testing & CI:** Pytest, HTTPX, GitHub Actions
- **Containerisation:** Docker, Docker Compose (non-root runtime user)

---

## 5. Project Structure

```text
enterprise-agentic-rag-assistant/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app factory, lifespan, middleware, endpoints
│   ├── config.py            # Environment-based Pydantic Settings
│   ├── database.py          # SQLite schema, WAL mode, indexes, seed data, CRUD
│   ├── models.py            # Pydantic request/response & guardrail schemas
│   ├── rag.py               # Document extraction, sanitization, chunking, FAISS RAG
│   ├── guardrails.py        # Groq fail-closed structured input guardrail
│   ├── agent.py             # Gemini LangGraph StateGraph + MemorySaver agent
│   ├── tools.py             # search_policy_docs, check_ticket_status, create_escalation_ticket
│   └── logging_config.py    # JSON logging formatter + secret redaction filter
├── data/
│   ├── hr_leave_policy.md   # Demonstration HR policy knowledge base
│   ├── it_support_guide.md  # Demonstration IT support guide
│   ├── uploads/             # Uploaded documents (runtime, gitignored)
│   ├── faiss_index/         # Persisted FAISS vector index (runtime, gitignored)
│   └── support.db           # SQLite database (runtime, gitignored)
├── tests/
│   ├── __init__.py
│   ├── conftest.py          # Isolated temp dirs, FakeEmbeddings, mocked LLM fixtures
│   ├── test_health.py
│   ├── test_chat.py
│   ├── test_ingest.py
│   ├── test_database.py
│   └── test_guardrails.py
├── .github/
│   └── workflows/
│       └── tests.yml        # Automated CI checks without live API keys
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## 6. RAG Pipeline Details

Implemented in `app/rag.py`:

1. **Supported formats:** `.md`, `.txt`, and `.pdf` (UTF-8 validation for text/markdown; encrypted and malformed PDF rejection via `pypdf`).
2. **Chunking:** `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)` preserving `source` filename and `chunk_index` metadata.
3. **Embeddings:** Local CPU `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` with normalized embeddings — no external embedding API quota needed.
4. **Persistence & Auto-Indexing:** Saves to `data/faiss_index/` and reloads on startup. When absent, indexes only supported documents inside `data/` (explicitly skipping `support.db`, WAL/SHM files, and `faiss_index/`) plus any uploaded docs in `data/uploads/`.
5. **Incremental Ingestion:** `POST /ingest` validates extension, streaming byte size limit (`MAX_UPLOAD_SIZE_MB`), non-empty extracted text, and filename safety (sanitization + resolved directory containment check), then appends via `add_documents()` without overwriting previously indexed documents.
6. **Degraded Health Reporting:** If embedding model loading or index initialization fails, the app exposes `vector_index: "degraded"` via `GET /health` instead of silently faking readiness.

---

## 7. SQLite Database Design

Automatically initialized and idempotently seeded on startup (`data/support.db`), with `PRAGMA journal_mode=WAL;`, `PRAGMA busy_timeout=5000;`, and `PRAGMA foreign_keys=ON;`.

- **`tickets`** (`ticket_id` PK, `employee_name`, `issue`, `status`, `assigned_team`, `updated_at`)
  - Indexes: `idx_tickets_status`, `idx_tickets_assigned_team`
  - Seeded idempotently with 5 sample records (`TKT-101` through `TKT-105`) spanning `In Progress`, `Open`, `Pending User`, `Resolved`, and `Escalated`.
- **`escalations`** (`escalation_id` PK, `summary`, `priority` CHECK constraint, `status`, `created_at`)
  - Indexes: `idx_escalations_priority`, `idx_escalations_status`, `idx_escalations_created_at`
- **`escalation_sequence`** (single-row atomic counter) guarantees conflict-free sequential IDs formatted as `ESC-000001`, `ESC-000002`, etc. inside `BEGIN IMMEDIATE` transactions.

---

## 8. API Documentation & Examples

Interactive Swagger UI is automatically served at:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

When `API_KEY` is configured in `.env`, `POST /ingest` and `POST /chat` require the header `X-API-Key: <your-api-key>`. `GET /health` remains public for probes and container health checks.

### `GET /health`

```bash
curl -s http://localhost:8000/health | jq
```

Sample response:

```json
{
  "status": "healthy",
  "database": "connected",
  "vector_index": "ready",
  "groq_configured": true,
  "gemini_configured": true
}
```

### `POST /ingest`

Accepts multipart uploads (`.pdf`, `.md`, `.txt`).

```bash
curl -X POST http://localhost:8000/ingest \
  -H "X-API-Key: $API_KEY" \
  -F "file=@company_policy.pdf"
```

*(Omit `-H "X-API-Key: ..."` if `API_KEY` is left empty in `.env`.)*

Sample response:

```json
{
  "filename": "company_policy.pdf",
  "chunks_created": 8,
  "status": "success"
}
```

### `POST /chat`

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "session_id": "employee-session-001",
    "query": "How many annual leave days are available?"
  }'
```

Sample allowed response:

```json
{
  "answer": "Full-time employees are entitled to 20 paid annual leave days per calendar year, accrued at approximately 1.67 days per month. Up to 5 unused days can be carried over and must be used by March 31. (Source: hr_leave_policy.md)",
  "tools_used": ["search_policy_docs"],
  "sources": ["hr_leave_policy.md"],
  "guardrail_triggered": false,
  "latency_ms": 420
}
```

Sample blocked response:

```json
{
  "answer": "I am an Enterprise Support & Policy Assistant and can only help with HR policies, IT support documentation, support tickets, and service escalations. Please ask a work-related support question.",
  "tools_used": [],
  "sources": [],
  "guardrail_triggered": true,
  "latency_ms": 180
}
```

---

## 9. Local Installation & Usage

### Prerequisites
- Python **3.11+**
- A **Groq API key** (`GROQ_API_KEY`)
- A **Google Gemini API key** (`GOOGLE_API_KEY`)

### Setup

```bash
git clone https://github.com/NithishKumar-24/enterprise-agentic-rag-assistant.git
cd enterprise-agentic-rag-assistant

python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

### Environment Configuration

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY, GOOGLE_API_KEY, and optionally API_KEY
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | `""` | API key for Groq input guardrail (`llama-3.1-8b-instant`) |
| `GOOGLE_API_KEY` | `""` | API key for Google Gemini agent (`gemini-2.5-flash`) |
| `API_KEY` | `""` | Optional shared secret enforced via `X-API-Key` on `/chat` and `/ingest` |
| `HOST` | `0.0.0.0` | Uvicorn bind address |
| `PORT` | `8000` | HTTP server port |
| `DATA_DIR` | `data` | Directory for seed docs, uploads, and `support.db` |
| `VECTOR_STORE_PATH` | `data/faiss_index` | Persisted FAISS index directory |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local HuggingFace embedding model |
| `EMBEDDING_DEVICE` | `cpu` | Device passed to sentence-transformers |
| `LOG_LEVEL` | `INFO` | Structured JSON log level |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum allowed upload size in MiB |

### Run the Application

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000/docs` in your browser.

---

## 10. Running with Docker

```bash
cp .env.example .env
# Populate GROQ_API_KEY and GOOGLE_API_KEY inside .env

docker compose up --build -d
docker compose logs -f
```

Persistent volumes automatically store:
- `app_data` → `/app/data` (`support.db`, `uploads/`, `faiss_index/`)
- `hf_cache` → `/app/.cache/huggingface` (cached embedding model weights across container rebuilds)

Stop containers cleanly:

```bash
docker compose down
```

---

## 11. Automated Testing

All automated tests use isolated temporary directories, deterministic hash-based fake embeddings, and mocked Groq/Gemini calls — **no live API keys or model downloads are required**.

```bash
python -m compileall -q app tests
python -m pytest -v
```

Test coverage includes:
- `tests/test_health.py` — live health checks, degraded RAG state, DB failure handling, unauthenticated `/health`.
- `tests/test_database.py` — WAL mode, indexes, idempotent seeding (`TKT-101`–`TKT-105`), auto-recovery on missing DB, ticket lookup, SQL injection resistance, escalation sequencing (`ESC-000001`), duplicate prevention, priority validation.
- `tests/test_ingest.py` — PDF, Markdown, TXT uploads, invalid extensions (`415`), empty files (`400`), oversized files (`413`), malformed PDFs (`400`), filename sanitization & path traversal protection, incremental FAISS retrieval, DB/index exclusion, `X-API-Key` auth.
- `tests/test_guardrails.py` — allowed enterprise categories, blocked `OFF_TOPIC` / `UNSAFE` / prompt-injection queries, Python-side allowlist enforcement, fail-closed behavior on Groq timeouts & invalid responses.
- `tests/test_chat.py` — response contract, session `thread_id` persistence, multi-turn per-request `tools_used` / `sources` isolation, blocked queries never invoking Gemini, validation errors (`422`), provider outages (`503`), API key auth (`401`).

---

## 12. Limitations & Future Enhancements

- **In-memory checkpoints:** `MemorySaver` stores LangGraph session history inside process memory; restarting the server or scaling across multiple replicas loses conversation state. Swap `MemorySaver` for `SqliteSaver`, `PostgresSaver`, or Redis checkpointer for durable multi-instance deployments.
- **Single-node SQLite & FAISS:** Ideal for demos and small internal deployments. For high-concurrency enterprise traffic, migrate tickets/escalations to PostgreSQL and vectors to pgvector, Qdrant, or OpenSearch.
- **Authentication & RBAC:** Extend optional `X-API-Key` auth to corporate OIDC/JWT SSO so ticket lookups and HR queries enforce employee-level permissions.
- **Document lifecycle management:** Add `GET /documents` and `DELETE /documents/{filename}` with chunk-level re-indexing and deduplication hashes.
- **Observability:** Export OpenTelemetry traces, Prometheus metrics (guardrail block rate, tool latency, RAG hit scores), and automated RAG evaluation suites (faithfulness, groundedness, recall@k).
