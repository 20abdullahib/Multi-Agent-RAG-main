# Getting Started

This guide walks you from a fresh clone to a running Multi-Agent RAG API.

---

## Prerequisites

| Requirement | Details |
|-------------|---------|
| OS | Windows, Linux, or macOS |
| Python | 3.10 or newer (the development environment uses 3.14) |
| RAM | 4 GB minimum for the full stack; extra headroom recommended for local LLM inference |
| Disk | ~2.5 GB for Python packages + the local answer model (Gemma 2 2B ~1.5 GB; embeddings run in the cloud) |
| Redis | Optional - only needed for response caching (Docker or native install) |
| OpenRouter API key | Optional - enables LLM-based planning on the free tier. Without it the Planner silently falls back to rule-based logic |
| NVIDIA API key | **Required** - `NVIDIA_API_KEY` for the cloud embedding API (`integrate.api.nvidia.com`). The local Gemma answer model downloads from HuggingFace once (gated - accept the license, see step 6) |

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
# OpenRouter (Planner Agent - free tier)
OPENROUTER_API_KEY="sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
PLANNER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free

# Redis cache
REDIS_URL=redis://localhost:6379/0
CACHE_TTL=3600
CACHE_ENABLED=True

# Answer Agent (local Gemma 2)
ANSWER_MODEL=google/gemma-2-2b-it
DEVICE=cpu
TEMPERATURE=0.3
MAX_TOKENS=512
USE_4BIT=True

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

## 6. Gemma 2 Access (First Download Only)

Embeddings no longer use HuggingFace (they run on the NVIDIA API). The local answer model `google/gemma-2-2b-it` still downloads from HuggingFace once and is a gated model:

1. Log in at huggingface.co, open the model page, and accept Google's license.
2. Create an access token and authenticate, e.g. `huggingface-cli login`, or set the `HF_TOKEN` environment variable.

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
3. Initializes the shared cloud embeddings client (NVIDIA API), then instantiates the four agents: Retriever (ChromaDB search), Planner (Nemotron via OpenRouter), Reasoner (NVIDIA embeddings + cross-encoder), Answer (Gemma 2 local). The first run downloads the Gemma and cross-encoder weights.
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
| 401/403 when downloading Gemma 2 | Gated model - accept the license on HuggingFace and provide a token (`huggingface-cli login` or `HF_TOKEN`). |
| Embedding requests fail with 401 | Missing/invalid `NVIDIA_API_KEY` - create a key at build.nvidia.com and set it in `.env`. |
| Embedding requests fail with 429 | NVIDIA API rate limit - the client retries with backoff; lower request volume or upgrade your NVIDIA account. |
| `Embedding failed after N attempts` | No network access to integrate.api.nvidia.com (proxy/firewall) or the service is temporarily down. |
| Logs say `Planner: Using rule-based logic (LLM unavailable)` | Missing/invalid `OPENROUTER_API_KEY`, or the free model is temporarily unavailable. The pipeline continues with heuristics. |
| First request is very slow | Models are downloading (several GB). Subsequent requests are faster; CPU inference adds a few seconds per answer. |
| 4-bit quantization warning on CPU | `bitsandbytes` 4-bit mainly targets CUDA. On CPU-only machines the code detects the failure and **falls back to a full-precision load** - this is expected. |
| `ModuleNotFoundError: src` | Run scripts from the project root (`python main.py`), not from inside `src/`. |
| Port 8000 already in use | Stop the other process or edit the `uvicorn.run(...)` call at the bottom of `main.py`. |
| Vector store returns empty results | The DB is empty - run `python scripts/ingest_data.py` first (check the document count in `/health`). |