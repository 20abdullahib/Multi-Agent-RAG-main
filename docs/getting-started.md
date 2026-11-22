# Getting Started

This guide walks you from a fresh clone to a running Multi-Agent RAG API.

---

## Prerequisites

| Requirement | Details |
|-------------|---------|
| OS | Windows, Linux, or macOS |
| Python | 3.10 or newer (the development environment uses 3.14) |
| RAM | 4 GB minimum for the full stack; extra headroom recommended for local LLM inference |
| Disk | ~2.5 GB for Python packages; no LLM models are downloaded (embeddings + planner + answer run in the NVIDIA cloud; only a ~80 MB cross-encoder is fetched once) |
| Redis | Optional - only needed for response caching (Docker or native install) |
| NVIDIA API keys | **Required** - `NVIDIA_API_KEY` (embeddings) and `NVIDIA_LLM_API_KEY` (planner + answer chat model) for `integrate.api.nvidia.com` |

---

## 1. Clone and Enter the Project

```bash
git clone <your-repo-url>
cd Multi-Agent-RAG
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Notes:

- `requirements.txt` is a **full freeze** of the environment (every transitive dependency, pinned).
- The file is saved as UTF-16 with a BOM. pip detects the BOM and reads it correctly, but if your tooling complains, re-save it as UTF-8:

```powershell
Get-Content requirements.txt | Set-Content -Encoding UTF8 requirements.txt
```

- The first install is heavy (PyTorch, transformers, chromadb, sentence-transformers). Expect several minutes.

## 4. Configure the Environment

Create a `.env` file in the project root (next to `main.py`). Template:

```dotenv
# NVIDIA LLM (Planner + Answer - cloud)
NVIDIA_LLM_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
PLANNER_MODEL=mistralai/mistral-large-4-1t-a52b
ANSWER_MODEL=mistralai/mistral-large-4-1t-a52b
REASONING_EFFORT=high

# Redis cache
REDIS_URL=redis://localhost:6379/0
CACHE_TTL=3600
CACHE_ENABLED=True

# LLM generation
TEMPERATURE=0.5
MAX_TOKENS=4096

# NVIDIA (cloud embeddings - REQUIRED)
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxx
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1

# Embedding models
EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-8b
CROSS_ENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

# Memory
MAX_HISTORY=10
```

> **Warning (port mismatch):** the repository's checked-in `.env` uses `redis://localhost:6381/0`, while `docker-compose.yml` publishes Redis on **6379**. Either change `REDIS_URL` to port 6379 or remap the port in compose. If Redis is unreachable, the app logs a warning and **disables the cache automatically** - the API keeps working.

> **Security:** never commit a real API key. If a key has ever been committed, rotate it at OpenRouter immediately. See the [Development Guide](development.md).

Full variable reference: [configuration.md](configuration.md).

## 5. Start Redis (Optional)

Option A - Docker (recommended, matches `docker-compose.yml`):

```bash
docker compose up -d
# Runs redis:7-alpine as container "multiagent_redis" on port 6379 with a persistent volume.
```

Option B - native Redis: install and run `redis-server`, then make sure `REDIS_URL` points to it.

Option C - skip Redis entirely: set `CACHE_ENABLED=False` (or just ignore the startup warning).

## 6. First-Run Downloads

No LLM models are downloaded: embeddings, planning, and answering all run in the NVIDIA cloud (`integrate.api.nvidia.com`). The only first-run download is the ~80 MB cross-encoder re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) used by the Reasoner.

## 7. Ingest the Sample Documents

```bash
python scripts/ingest_data.py
```

What it does:

- Creates the persistent ChromaDB store at `./data/chroma_db` (collection `rag_documents`).
- Inserts **6 sample documents** (`doc_1` ... `doc_6`) - a mix of Persian and English texts about AI, embeddings, LLMs, ChromaDB, RAG, and evaluation metrics.
- **Embedding model change:** vectors from different embedding models are incompatible - if you previously ingested with BGE-M3 (or any other model), delete ``./data/chroma_db`` before re-running this script.
- **Idempotent:** if the store already contains documents it skips ingestion. To rebuild from scratch, delete `./data/chroma_db` (or temporarily set `reset_db=True` in the script).

## 8. Run the API Server

```bash
python main.py
```

Startup sequence (all steps are logged):

1. Loads `.env` and configures logging.
2. Initializes the persistent `VectorStoreManager` and logs the document count.
3. Initializes the shared cloud embeddings client (NVIDIA API), then instantiates the four agents: Retriever (ChromaDB search), Planner (NVIDIA Mistral), Reasoner (NVIDIA embeddings + cross-encoder), Answer (NVIDIA Mistral cloud). No large downloads: only the ~80 MB cross-encoder on first run.
4. Connects Redis (auto-disables on failure) and creates the in-process conversation memory.
5. Builds the `GatewayOrchestrator` and injects it (plus the shared embeddings client) into the API routes.
6. Mounts the web console from `frontend/` at `/` (embeddings tester, chat, system tabs).
7. Serves with Uvicorn on `http://0.0.0.0:8000` (reload disabled).

If any **core** component fails to initialize, startup aborts with `sys.exit(1)`. Cache/memory failures are non-fatal by design.

## 9. Verify the Installation

```bash
# Health check (shows DB count, agents, cache and memory stats)
curl http://localhost:8000/health

# Ask a question (Persian or English)
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_1", "session_id": "sess_1", "text": "What is RAG?"}'
```

The system is tuned for **Persian answers** (the answer prompt instructs the model to reply in Persian/Farsi), but it also handles English queries and documents.

Interactive Swagger UI: <http://localhost:8000/docs>
Web console: <http://localhost:8000/> - the **Embeddings** tab is a live tester for the cloud embedding model (vector preview + cosine-similarity compare).

## 10. Next Steps

- Understand the pipeline: [Architecture](architecture.md)
- Tune behavior: [Configuration](configuration.md)
- Explore endpoints: [API Reference](api-reference.md)

---

## Troubleshooting

| Symptom | Cause / Fix |
|---------|-------------|
| `Redis connection failed ... Cache disabled` warning at startup | Redis is not running or `REDIS_URL` is wrong. Remember the 6379 vs 6381 sample mismatch. The API still works without cache. |
| Answer requests fail with 401/404 | `NVIDIA_LLM_API_KEY` missing/invalid, or `ANSWER_MODEL` is not enabled for your NVIDIA account. |
| Embedding requests fail with 401 | Missing/invalid `NVIDIA_API_KEY` - create a key at build.nvidia.com and set it in `.env`. |
| Embedding requests fail with 429 | NVIDIA API rate limit - the client retries with backoff; lower request volume or upgrade your NVIDIA account. |
| `Embedding failed after N attempts` | No network access to integrate.api.nvidia.com (proxy/firewall) or the service is temporarily down. |
| Logs say `Planner: Using rule-based logic (LLM unavailable)` | The NVIDIA planning call timed out or `NVIDIA_LLM_API_KEY` is missing/invalid. The pipeline continues instantly with heuristics. |
| First answer is slow | Reasoning models can take tens of seconds (`reasoning_effort=high`). Lower `REASONING_EFFORT` in `.env` for speed. |

| `ModuleNotFoundError: src` | Run scripts from the project root (`python main.py`), not from inside `src/`. |
| Port 8000 already in use | Stop the other process or edit the `uvicorn.run(...)` call at the bottom of `main.py`. |
| Vector store returns empty results | The DB is empty - run `python scripts/ingest_data.py` first (check the document count in `/health`). |