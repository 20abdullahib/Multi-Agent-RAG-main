# Development Guide

Everything you need to work on the codebase: tests, conventions, extension recipes, and the full list of known issues.

---

## Development Setup

Follow [Getting Started](getting-started.md). For code changes you typically want the cache disabled and a small corpus:

```dotenv
CACHE_ENABLED=False
```

## Running Tests

pytest is **not** in `requirements.txt` - install it once:

```bash
pip install pytest            # optional: pytest-cov for coverage

pytest tests/ -v              # run the suite
pytest --cov=src tests/       # with coverage
```

Current coverage is minimal: `tests/test_models.py` contains 2 unit tests validating the `Query` and `AgentResponse` schemas (required fields, defaults, error states). Good first contributions: agent unit tests using `src/agents/mock_agents.py`, and tests for `RAGEvaluator`.

## Manual Smoke Scripts

| Script | What it does |
|--------|--------------|
| `test_gemma_local.py` / `test_openrouter.py` | REMOVED - these manual scripts triggered large LLM downloads (Gemma ~1.5 GB / PersianPhi ~7.6 GB), which is no longer permitted. The cloud agents need no local models. |

## Code Conventions

- **Standard output envelope:** every agent returns `AgentResponse`; never raise across agent boundaries.
- **Error handling:** broad `try/except` per agent `process()`; log with `logger.exception`; failures become `success=False` responses.
- **Async hygiene:** offload CPU-bound work with `await asyncio.to_thread(...)` (see Retriever, Reasoner).
- **Logging:** module-level `logging.getLogger(__name__)`; startup logs in `main.py` use emoji prefixes (existing style).
- **Typing & docs:** type hints and docstrings on constructors and public methods; Pydantic v2 models for all cross-boundary data.
- **Scripts:** standalone scripts do `sys.path.append(<project root>)` and import from `src.*`; run them from the repo root.
- **Naming:** snake_case modules/functions, PascalCase classes; agent instance names describe the model (e.g. `Planner_Nemotron3`).

## How to Extend

### Add a new agent

See the step-by-step at the end of [agents.md](agents.md).

### Swap the answer LLM

1. Set `ANSWER_MODEL=<model-id>` (and `TEMPERATURE`, `MAX_TOKENS`, `REASONING_EFFORT` as needed) - the model must be available on the NVIDIA endpoint.
2. `NVIDIAAnswerAgent` uses a plain system + user chat prompt - adjust `SYSTEM_PROMPT` in `src/agents/answer_agent_nvidia.py` if the new model needs different instructions.

### Change the embedding model

1. Set `EMBEDDING_MODEL=<model-id>` - `main.py` now wires it to **both** the vector store and the Reasoner dedup (one shared `NVIDIAEmbeddings` client).
2. Delete `./data/chroma_db` and re-run `scripts/ingest_data.py` (vectors from different models are incompatible).
3. Verify the new model is available on the NVIDIA API endpoint (`integrate.api.nvidia.com`).

### Activate the metadata filters

`PlanOutput.filters` is already in the schema. Chroma supports `where` filters - thread `plan.filters` into `VectorStoreManager.search(...)` when you want category/date scoping.

### Fill in the placeholders

`src/core/reranker.py`, `src/memory/session.py`, `src/memory/long_term.py`, and the `Dockerfile` are empty on purpose (`src/core/embeddings.py` now hosts `NVIDIAEmbeddings`) - extract the reranking logic from `ReasonerAgent`, add a Redis- or file-backed session/long-term memory, and containerize the app (see [Deployment](deployment.md)).

---

## Frontend (Web Console)

- Location: `frontend/` - vanilla HTML + CSS + JS, **no build step**, no frameworks.
- Served by `main.py` via `app.mount("/", StaticFiles(directory=..., html=True))`, registered **after** all API routes so `/v1/*` and `/health` keep priority.
- Same-origin API calls (no CORS needed): `/v1/embed`, `/v1/chat`, `/health`, `/v1/embed/info`.
- To extend: edit `index.html` / `styles.css` / `app.js` and refresh the browser - no rebuild.

## Local LLM layer (disabled)

The local Gemma 2 2B answer agent was removed from the active path: large LLM downloads (~1.5 GB+) are not permitted without explicit approval.

- Kept for documentation: `src/agents/answer_agent_local.py` (local Gemma 2, 4-bit attempt, Persian prompt, chunked streaming).
- The commented block in `main.py` (Step 2.2) shows the exact re-enable steps.
- To re-enable later as a fallback layer: swap `NVIDIAAnswerAgent` for `LocalAnswerAgent` in `main.py`, restore the `.env` keys (`ANSWER_MODEL=google/gemma-2-2b-it`, `DEVICE=cpu`, `USE_4BIT=True`), and accept the one-time gated HuggingFace download.

## Known Issues and Gotchas

1. **Committed API key.** The checked-in `.env` contains a real OpenRouter key. Rotate it at OpenRouter, generate a fresh one, and keep it only in a local (gitignored) `.env`. Never paste real keys into docs, chats, or commits.
2. **Redis port mismatch.** Sample `.env`: `redis://localhost:6381/0`; `docker-compose.yml`: `6379`. Align one of them or the cache silently disables.
3. **Empty `Dockerfile`.** Only Redis is containerized today; see [Deployment](deployment.md) for a suggested app image.
4. **`src/utils/config.py` is broken if imported.** Its `Settings` requires `openai_api_key`, which the sample `.env` does not define -> `ValidationError` at import. The running app does not import it (it uses `os.getenv` directly). Either remove the class, give the field a default, or add the key to `.env`.
5. **UTF-16 encoded text files.** `requirements.txt` and `.gitignore` are saved as UTF-16 (with BOM). pip and git cope with the BOM, but many editors/CI lint tools misread them. Re-save as UTF-8 if your toolchain complains:
   `Get-Content requirements.txt | Set-Content -Encoding UTF8 requirements.txt`
6. **Empty placeholder modules.** `src/core/embeddings.py`, `src/core/reranker.py`, `src/memory/session.py`, `src/memory/long_term.py`, `src/evaluation/__init__.py` are empty (see placeholders section above).
7. **`/v1/chat/stream` loses context.** The route runs the full pipeline, then calls `answer_agent.stream(query, {})` with an **empty** shared context. The streamed answer is generated without the retrieved context (and generation happens twice). Fix: capture the `final_context` from the pipeline run and pass it into `stream(...)`.
8. **`shared_context["final_docs"]` is clobbered.** `ReasonerAgent` writes a list of doc dicts, but the orchestrator then merges the Reasoner `metadata` (which contains `final_docs` as an int count) over it. Anything reading `final_docs` after the merge sees an `int`. Use `final_context` instead (or rename the metadata key).
9. **(RESOLVED)** The cloud `NVIDIAAnswerAgent` runs the chat call in a worker thread (`asyncio.to_thread`) with a hard `asyncio.wait_for` cap, so the event loop is no longer blocked and requests cannot hang forever.
10. **Streaming is chunked, not token-level.** `stream()` generates the full text first, then slices it into 10-char pieces.
11. **In-process conversation memory.** History lives in one Python process: it is lost on restart and not shared across Uvicorn workers. With `--workers > 1` users will see amnesia. The `long_term.py`/`session.py` placeholders are the natural place for a Redis-backed fix.
12. **`clear_memory()` cannot clear all sessions.** With `session_id=None` it returns `False` by design; only per-session clearing works.
13. **Redis `clear()` uses `KEYS`.** Acceptable for small deployments; prefer `SCAN` under load.
14. **No API authentication.** The service has no auth, CORS, or rate limiting - do not expose it publicly without adding them.
15. **(OBSOLETE)** The local Gemma 4-bit path was removed together with the local LLM layer; `bitsandbytes` was dropped from the requirements.
16. **Embeddings are a hard cloud dependency.** Retrieval and dedup embeddings call the NVIDIA API (`nvidia/nemotron-3.5-embed-8b` at `integrate.api.nvidia.com`): missing `NVIDIA_API_KEY`, network issues, or rate limits (HTTP 429) fail the request. The client sends one text per request (the endpoint rejects multi-text batches with HTTP 422), retries with exponential backoff, uses `input_type=query` for searches / `passage` for documents, and L2-normalizes vectors client-side. After changing `EMBEDDING_MODEL`, rebuild the index (delete `data/chroma_db`, re-ingest).
17. **`langchain-openai` hard-crashes on Python 3.14.** Importing/using `ChatOpenAI` (the pydantic-v1 compatibility layer) kills the interpreter without a traceback in this environment. `PlannerAgent` therefore uses the OpenAI SDK directly with a JSON structured-output prompt - do not re-introduce LangChain chat models here. `langchain-openai` remains in the freeze only as an unused transitive pin.
18. **(RESOLVED by auto-rebuild) Stale index dimension mismatch.** `Collection expecting embedding with dimension of 1024, got 4096` - the chat index had been built with BGE-M3 (1024-dim) before the switch to the NVIDIA embedding model (4096-dim). `VectorStoreManager` now probes the stored vector dimension at startup: on mismatch it wipes and recreates the index when `AUTO_REBUILD_INDEX=true`, and `main.py` re-ingests the built-in sample documents when `AUTO_INGEST_SAMPLE=true`. Set `AUTO_REBUILD_INDEX=false` for a loud error instead.

## Security Checklist

- [ ] Rotate the leaked OpenRouter key; verify `.env` stays gitignored.
- [ ] Add authentication (e.g. API-key header dependency in FastAPI) before any external exposure.
- [ ] Add rate limiting (e.g. `slowapi`) - the pipeline is expensive.
- [ ] Sanitize/limit `query.text` length to bound prompt size and cost.
- [ ] Review logs: agents log query prefixes; avoid logging secrets.
- [ ] Pin and audit dependencies periodically (`requirements.txt` is a full freeze).

## Suggested Roadmap

1. Fix issues 7, 8, 9 (streaming context, key clobbering, blocking generation).
2. Containerize the app; wire `EMBEDDING_MODEL` consistently.
3. Redis-backed memory (`session.py` / `long_term.py`) for multi-worker deployments.
4. Extend evaluation: pipeline-level ranking, answer-quality metrics, latency tracking.
5. Add auth + rate limiting for production.