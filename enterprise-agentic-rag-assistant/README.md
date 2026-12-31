# Enterprise Support & Policy AI Agent

A modular enterprise employee-support assistant built with FastAPI, LangGraph, Gemini, Groq, local MiniLM embeddings, FAISS, and SQLite. It answers HR policy and IT support questions from an indexed knowledge base, checks sample support tickets, and records explicitly requested escalations.

> **Demo data:** The HR/IT policies and five ticket records in this repository are fictional examples. Replace them with reviewed company-approved content before using this system with employees.

## Architecture

```text
                 Employee / Internal Client
                            |
                      FastAPI :8000
                  /health  /ingest  /chat
                            |
                    Input Guardrail
                 Groq GPT-OSS 20B
                            |
                 Relevant + Safe Request?
                      /           \
                    No             Yes
                    |               |
             Polite refusal    LangGraph Agent
                              Gemini 3.5 Flash Lite
                              MemorySaver
                                    |
                 +------------------+------------------+
                 |                  |                  |
           Policy Search       Ticket Lookup     Escalation Create
                 |                  |                  |
          FAISS Vector DB        SQLite DB          SQLite DB
                 |                  |
        MiniLM Local Embeddings   tickets / escalations
                 |
        Markdown / Text / PDF
          Knowledge Documents
```

## Capabilities

- **Policy RAG:** `RecursiveCharacterTextSplitter` creates 500-character chunks with 50-character overlap. `sentence-transformers/all-MiniLM-L6-v2` creates local CPU embeddings; FAISS persists its index in `data/faiss_index/`.
- **Supported ingestion:** Markdown, text, and PDF documents. The initial knowledge base is indexed on startup when no saved FAISS index exists. `POST /ingest` adds new documents to the index.
- **Dual-model design:** Groq's `openai/gpt-oss-20b` classifies requests before agent tools are reached. Gemini's `gemini-3.5-flash-lite` runs the LangGraph ReAct agent and chooses among policy search, ticket lookup, and escalation tools. Model IDs are environment-configurable. These defaults replace the originally requested `llama-3.1-8b-instant` and `gemini-2.5-flash`, which are no longer general-purpose current defaults on the respective providers.
- **Conversation memory:** LangGraph `MemorySaver` checkpoints state by `session_id` (`thread_id`). This is process-local memory, not durable cross-restart storage.
- **Ticketing:** SQLite is initialized automatically with the `tickets` and `escalations` tables and five demo tickets (`TKT-101` to `TKT-105`).
- **Offline development:** When API keys are absent, a deterministic local classifier and tool workflow allow basic development and tests without external model calls. The fallback is not a replacement for the Groq safety classifier or Gemini agent in production.
- **API docs:** Swagger UI is available at `/docs`, with ReDoc at `/redoc`.

## Technology stack

| Area | Technology |
| --- | --- |
| API | FastAPI, Uvicorn |
| Validation and configuration | Pydantic v2, python-dotenv |
| Agent orchestration | LangGraph, LangChain Core / Community |
| Input routing | ChatGroq, `openai/gpt-oss-20b` |
| Agent LLM | ChatGoogleGenerativeAI, `gemini-3.5-flash-lite` |
| Local embeddings | `langchain-huggingface` + Sentence Transformers, `all-MiniLM-L6-v2` |
| Vector retrieval | FAISS CPU |
| Document parsing | pypdf |
| Persistence | SQLite |
| Tests | pytest, httpx, FastAPI TestClient |

All direct Python dependencies are pinned in `requirements.txt`. The Docker image targets Python 3.11. `langchain-community` is pinned because its FAISS vector-store integration is part of the requested stack; note that the upstream project has been archived, so plan a migration to a maintained vector-store integration for long-term enterprise maintenance.

## Project layout

```text
enterprise-agentic-rag-assistant/
├── app/
│   ├── __init__.py
│   ├── agent.py             # LangGraph tools, Gemini agent, offline fallback
│   ├── config.py            # Environment-backed settings
│   ├── database.py          # SQLite schema, seed data, ticket/escalation functions
│   ├── guardrails.py        # Groq input classification and local fallback
│   ├── main.py              # FastAPI routes and application lifespan
│   ├── rag.py               # Load, split, embed, persist, and search documents
│   └── schemas.py            # Pydantic API contracts
├── data/
│   ├── hr_leave_policy.md
│   └── it_support_guide.md
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_database.py
│   ├── test_agent.py
│   └── test_guardrails.py
├── .github/workflows/tests.yml
├── .dockerignore
├── .gitignore
├── Dockerfile
├── env.example
├── README.md
└── requirements.txt
```

## Model and dependency notes

The requested initial Groq and Gemini model IDs have since been retired for general use. This project defaults to Groq `openai/gpt-oss-20b` and Gemini `gemini-3.5-flash-lite`. See the [Groq model deprecation notice](https://console.groq.com/docs/deprecations) and [Google Gemini API deprecations](https://ai.google.dev/gemini-api/docs/deprecations#gemini-2.5-flash-models). Override `GROQ_MODEL` and `GEMINI_MODEL` only with models enabled for your API accounts.

The requested `langchain-community` dependency is retained for its FAISS vector-store adapter. Its upstream repository has been archived; it should be treated as a compatibility dependency and reviewed for migration in a maintained production deployment. Hugging Face embeddings are loaded through the separate `langchain-huggingface` package.

## Local setup

### 1. Requirements

- Python 3.11 or newer
- `pip` and `venv`
- Optional: Groq and Google AI Studio API keys for live model calls
- A working internet connection on first RAG initialization to download the MiniLM model weights. Subsequent starts reuse the local model cache and FAISS index.

### 2. Create an environment and install dependencies

```bash
git clone https://github.com/NithishKumar-24/enterprise-agentic-rag-assistant.git
cd enterprise-agentic-rag-assistant
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure API keys

Copy `env.example` to `.env` and add your own credentials:

```bash
cp env.example .env
```

Set `GROQ_API_KEY` and `GOOGLE_API_KEY`. Keep `.env` private; it is excluded from Git. The application still starts without these keys and uses its local offline fallback, but live Groq/Gemini calls are enabled only when the corresponding keys are configured. Current defaults are `openai/gpt-oss-20b` and `gemini-3.5-flash-lite`; set `GROQ_MODEL` or `GEMINI_MODEL` to override them when your provider account supports another model.

### 4. Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

On startup, the application creates `data/support.db`, seeds five example tickets, and builds the FAISS index if one does not already exist. The first embedding-model download may take several minutes and requires outbound network access. If the vector index cannot be initialized, `/health` reports a degraded status and logs the startup error.

Open the interactive API documentation at <http://localhost:8000/docs>.

## API reference and curl examples

### `GET /health`

Returns API/index readiness, vector count, model mode, and any retrieval initialization error.

```bash
curl http://localhost:8000/health
```

### `POST /chat`

Request body:

```json
{
  "session_id": "employee-001",
  "query": "How many annual leave days do employees receive?"
}
```

Example:

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"employee-001","query":"How do I reset my VPN?"}'
```

Response fields include `answer`, `tools_used`, `sources`, `guardrail_triggered`, and `latency_ms`. Keep a stable `session_id` for follow-up turns in the same process. Use a different session ID for each conversation.

Ticket lookup example:

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"employee-001","query":"Check ticket TKT-101"}'
```

Escalation example:

```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"employee-001","query":"Please escalate my VPN issue with high priority"}'
```

### `POST /ingest`

Upload one `.md`, `.txt`, or `.pdf` file as multipart form data. The maximum upload size defaults to 15 MB and can be changed with `MAX_UPLOAD_BYTES`.

```bash
curl -X POST http://localhost:8000/ingest \
  -F 'file=@./new_remote_work_policy.md'
```

The response contains the original `filename`, `chunks_added`, and `index_status`. Uploaded files are stored under `data/uploads/` with a generated prefix and are added to the persistent vector index.

## Run tests

The tests use temporary SQLite databases and mock API-facing model/agent behavior. They do not require Groq or Gemini keys and do not download the embedding model.

```bash
pytest -q
```

## Docker

Build the image:

```bash
docker build -t enterprise-support-agent:latest .
```

Run it, mounting `data/` to persist the SQLite database, uploaded files, and FAISS index across container recreation:

```bash
docker run --rm -p 8000:8000 \
  -e GROQ_API_KEY="$GROQ_API_KEY" \
  -e GOOGLE_API_KEY="$GOOGLE_API_KEY" \
  -v "$(pwd)/data:/app/data" \
  enterprise-support-agent:latest
```

For production, inject credentials from a secret manager rather than putting them in an image or source file. The first container start downloads MiniLM weights if they are not cached. The container runs as a non-root user and exposes port 8000.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | unset | Enables Groq guardrail classification |
| `GOOGLE_API_KEY` | unset | Enables Gemini LangGraph agent |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq classifier model |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini agent model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `DATABASE_PATH` | `data/support.db` | SQLite database file |
| `DATA_DIR` | `data` | Knowledge documents and uploaded files |
| `FAISS_INDEX_DIR` | `data/faiss_index` | Persisted vector index |
| `MAX_UPLOAD_BYTES` | `15728640` | Maximum request upload size |
| `LOG_LEVEL` | `INFO` | Python log level |

## Production hardening checklist

This repository is a strong runnable project foundation, not a claim of a fully audited enterprise deployment. Before exposing it to real employee data:

1. Add enterprise authentication/SSO, role-based authorization, rate limiting, and audit logging.
2. Replace sample policies and ticket data with approved, access-controlled sources; define retention and deletion policies.
3. Put SQLite behind a managed database for multi-instance deployments, and use a durable shared checkpointer if sessions must survive restarts or move between workers.
4. Review data residency, provider retention, contractual controls, and whether sending employee queries to external LLM APIs is permitted.
5. Treat model guardrails as defense-in-depth, not a security boundary. Add deterministic authorization and validation for every tool, prompt-injection testing, output filtering, and human review for high-impact escalations.
6. Add observability, backups, index versioning/rebuild procedures, and load/security testing before production release.

## License

Add the license appropriate for your organization before distributing this project.
