# Multi-Agent RAG System - Documentation

Welcome to the official documentation for the **Multi-Agent RAG System**: a production-ready Retrieval-Augmented Generation (RAG) pipeline built with **FastAPI**, **LangChain**, and **local LLMs**.

Four specialized agents cooperate on every request:

1. **Retriever** - semantic search over ChromaDB using `nvidia/nemotron-3.5-embed-8b` served by the NVIDIA API (4096-dim, multilingual, cloud)
2. **Planner** - decides the minimum number of documents needed (NVIDIA Mistral Large 4 via the NVIDIA API, with a rule-based fallback)
3. **Reasoner** - filters, deduplicates, and re-ranks documents (NVIDIA cloud embeddings + `ms-marco-MiniLM-L-6-v2` cross-encoder)
4. **Answer** - generates the final response in the cloud with `mistralai/mistral-large-4-1t-a52b` (NVIDIA API)

The system ships with Redis response caching, in-process conversation memory, Server-Sent Events (SSE) streaming, and a retrieval evaluation framework (Precision@k, Recall@k, MRR, Hit Rate).

---

## Documentation Map

| # | Document | What it covers |
|---|----------|----------------|
| 0 | [Project Overview](PROJECT_OVERVIEW.md) | **Start here** - the mission, the problem, and how the pieces fit |
| 1 | [Getting Started](getting-started.md) | Prerequisites, installation, first run, troubleshooting |
| 2 | [Architecture](architecture.md) | System design, agent pipeline, request lifecycle, data contracts |
| 3 | [Configuration](configuration.md) | Every environment variable, model reference, tuning tips |
| 4 | [API Reference](api-reference.md) | REST and SSE endpoints, request/response schemas, examples |
| 5 | [Agents](agents.md) | Deep dive into each agent and the shared-context contract |
| 6 | [Core Components](core-components.md) | Orchestrator, vector store, Redis cache, conversation memory |
| 7 | [Evaluation](evaluation.md) | Metrics, scripts, datasets, and current benchmark results |
| 8 | [Project Structure](project-structure.md) | Annotated map of every file in the repository |
| 9 | [Deployment](deployment.md) | Docker, Redis, and production readiness checklist |
| 10 | [Development Guide](development.md) | Testing, conventions, how to extend, known issues |
| 11 | [Market RAG](market-rag.md) | Supabase-backed market RAG: env vars, endpoints, indexing |
| 12 | [Smart Router](smart-router.md) | Thinking layer: prompt optimization + intent routing (normal/rag/database/tools) |
| 13 | [Chat](chat-persistence.md) | Persistent conversations, short/long-term memory, personal facts in Supabase, CV-profile re-injection on follow-up turns |
| 14 | [Uploads](uploads.md) | CV / resume uploads: Supabase Storage bucket, `uploaded_files` table, chat `+` menu, Uploads tab |
| 15 | [Tools](tools.md) | Tools system: `tools_registry` table, per-tool folders, ATS resume analyzer (certifications + links extraction, deterministic memory overwrite) + NVIDIA OCR |

---

## Quickstart (60 seconds)

```bash
# 1. Create a virtual environment (Python 3.10+)
python -m venv .venv
.\.venv\Scripts\activate        # Windows
source .venv/bin/activate       # Linux / macOS

# 2. Install dependencies (first install is heavy: torch, transformers, chromadb)
pip install -r requirements.txt

# 3. (Optional) Start Redis with Docker
docker compose up -d

# 4. Copy .env.example to .env, fill in your real keys (see configuration.md),
#    then ingest the sample documents
python scripts/ingest_data.py

# 5. Run the API server
python main.py
# Swagger UI  -> http://localhost:8000/docs
# Health check -> http://localhost:8000/health
# Web console -> http://localhost:8000/  (embeddings tester, chat, system)
```

> No large model downloads: embeddings, planning, and answering all run in the NVIDIA cloud (`NVIDIA_API_KEY` / `NVIDIA_LLM_API_KEY`). The only first-run download is the ~80 MB cross-encoder re-ranker.
> See [Getting Started](getting-started.md) for the complete walkthrough and troubleshooting.

---

## Feature Overview

| Feature | Implementation |
|---------|----------------|
| Multi-agent pipeline (Retriever -> Planner -> Reasoner -> Answer) | `src/agents/`, `src/core/orchestrator.py` |
| Persistent vector database (ChromaDB, collection `rag_documents`) | `src/core/vector_store.py` |
| LLM-based document planning with rule-based fallback | `src/agents/planner_agent.py` |
| Semantic deduplication (cosine > 0.85) + cross-encoder re-ranking | `src/agents/reasoner_agent.py` |
| Cloud answer generation (NVIDIA Mistral Large 4, reasoning_effort) | `src/agents/answer_agent_nvidia.py` |
| Redis response cache (per-user, TTL 3600 s, normalized keys) | `src/cache/redis_client.py` |
| In-process conversation memory (last 10 turns per session) | `src/memory/conversation_memory.py` |
| REST + SSE streaming API (versioned under `/v1`) | `src/api/routes.py`, `src/api/streaming.py` |
| Web console (sidebar nav: Ask / System, model controls for temperature + thinking, bottom status bar with tokens + latency + model) | `frontend/`, served at `/{APP_NAME}` by FastAPI StaticFiles (root + dash-less variants redirect) |
| Retrieval evaluation (Precision@5, Recall@5, MRR, Hit Rate) | `src/evaluation/metrics.py`, `scripts/` |
| Graceful degradation (cache, memory, planner LLM, and answer model can all fail without crashing the API) | `main.py`, orchestrator |
| File uploads (CV / resume): chat `+` menu + Uploads tab, Supabase Storage bucket auto-created, paths saved in `uploaded_files` | `src/uploads/`, `frontend/uploads.js` |
| CV profile extraction (certifications + links) with profile re-injection on every chat turn and deterministic overwrite of stale long-term memory | `src/tools/ats/ats_tool.py`, `src/api/routes.py`, `src/core/smart_ask.py` |

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API framework | FastAPI + Uvicorn (host `0.0.0.0`, port `8000`) |
| LLM orchestration | OpenAI SDK clients pointed at the NVIDIA endpoint (LangChain core for the Chroma/embeddings interfaces) |
| Vector database | ChromaDB 1.5.9, persistent client, telemetry disabled |
| Embeddings | `nvidia/nemotron-3.5-embed-8b` via the NVIDIA API (cloud) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer LLM | `mistralai/mistral-large-4-1t-a52b` (NVIDIA API, cloud) |
| Planner LLM | `mistralai/mistral-large-4-1t-a52b` (NVIDIA API, cloud) |
| Cache | Redis 7 (`redis-py`), optional |
| Config / validation | Pydantic v2, pydantic-settings, python-dotenv |
| Tests | pytest (unit tests for the data schemas) |
| Web console | Vanilla HTML/CSS/JS (no build step), served by FastAPI |

The full dependency freeze lives in `requirements.txt` (saved as UTF-16 - pip reads it correctly; see the [Development Guide](development.md) for details).

---

## Version and Status

- **API version:** 1.0.0 (defined in `main.py`)
- **Python:** 3.10+ (development environment uses 3.14)
- **License:** MIT

## Where to Go Next

- Setting the project up for the first time? Read [Getting Started](getting-started.md).
- Curious how a request flows through the agents? Read [Architecture](architecture.md).
- Integrating with the API? Jump straight to the [API Reference](api-reference.md).
- Planning to modify the code? The [Development Guide](development.md) lists conventions and known pitfalls.