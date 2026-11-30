# Configuration

Every runtime knob in the Multi-Agent RAG system, where it is read, and what it does.

---

## How Configuration Is Loaded

0. Copy `.env.example` to `.env` and fill in your real keys. `.env` is git-ignored
   (never commit it); `.env.example` is the committed template.
1. `main.py` calls `load_dotenv()` at startup, loading `.env` from the project root.
2. Components read values with `os.getenv("NAME", "default")` when they are constructed in `main.py`.
3. There is also a central `Settings` class in `src/utils/config.py` (pydantic-settings). **It is not used by the running application** and requires an `openai_api_key` field that the sample `.env` does not define - importing that module raises a validation error. See [Development Guide](development.md), known issue 4.

## Environment Variables

### Planner + Answer (NVIDIA API)

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `NVIDIA_LLM_API_KEY` | `None` | NVIDIA API key for the Planner + Answer chat models. If missing, the Planner runs in rule-based mode |
| `PLANNER_MODEL` | `mistralai/mistral-large-4-1t-a52b` | Model ID used for planning (JSON structured output) |
| `ANSWER_MODEL` | `mistralai/mistral-large-4-1t-a52b` | Chat model ID for the answer LLM |
| `TEMPERATURE` | `0.5` | Sampling temperature (0.0-1.0) |
| `MAX_TOKENS` | `4096` | `max_tokens` for generation |
| `REASONING_EFFORT` | `high` | Reasoning effort hint for the chat model (`low`/`medium`/`high`) |

### Redis Cache

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis DSN. Note: the checked-in `.env` uses port **6381** while `docker-compose.yml` exposes **6379** - align them |
| `CACHE_TTL` | `3600` | Cache entry lifetime in seconds |
| `CACHE_ENABLED` | `True` | Master switch for caching (`True`/`False`, case-insensitive) |

### Embeddings and Re-ranking

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-8b` | Cloud embedding model (NVIDIA API) used by both the `VectorStoreManager` (retrieval) and the `Reasoner` (dedup). `main.py` wires it to both and shares one client |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for re-ranking |

### Vector Database (embedding store)

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `VECTOR_DB` | `chroma` | `qdrant` = online Qdrant Cloud (embeddings stored online), `chroma` = local ChromaDB. Both implementations are kept; flip the variable to swap |
| `QDRANT_URL` | (none) | Qdrant cluster endpoint, e.g. `https://<cluster-id>.aws.cloud.qdrant.io` |
| `QDRANT_API_KEY` | (none) | Qdrant API key (used only when `VECTOR_DB=qdrant`) |

Switching notes: each backend keeps its own collections (`market_jobs`, `rag_documents`).
After switching, the target index starts empty - the market index auto-syncs on the
first ask (`MARKET_AUTO_SYNC=True`) or use Sync / Full rebuild in the System tab.
The ChromaDB code and data remain untouched and usable at any time.

### Chat (persistent conversations + memory)

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `CHAT_USER_ID` | `local-user` | Owner of chat sessions and personal facts; replace with real user ids when auth arrives |

Tables `chat_sessions`, `chat_messages` and `user_memory` are auto-created in
Supabase at startup (see chat-persistence.md). RLS is OFF for the local setup.

### App

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `APP_NAME` | `freelancer-assisatant-app` | URL path of the web console: `http://localhost:8000/{APP_NAME}`. Variants without dashes/with underscores redirect to it, and `/` redirects too |
| `DEBUG_MODE` | `False` | `true` = verbose DEBUG logging (Python + uvicorn), `false` = normal INFO logging |

### Smart Router

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `ROUTER_ENABLED` | `True` | Enables `POST /v1/ask`: the Router Agent thinks about the prompt, optimizes it and routes to normal / rag / database / tools |

### Market RAG (Supabase)

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `MARKET_AUTO_SYNC` | `True` | Before each market answer, check the DB row count and incrementally index new/changed jobs so answers always see fresh data |

### Index Maintenance

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `AUTO_REBUILD_INDEX` | `True` | On an embedding-dimension mismatch (e.g. after switching the embedding model), wipe and recreate the affected local Chroma index automatically. Set `False` to get a loud error instead |
| `AUTO_INGEST_SAMPLE` | `True` | When the chat index is empty (e.g. right after an auto-rebuild), re-ingest the built-in 6 sample documents so Chat works immediately |

### Memory

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `MAX_HISTORY` | `10` | Maximum messages kept per session (user + assistant counted together) |

### File uploads (CV / resume)

| Variable | Default | Notes |
|---|---|---|
| `UPLOAD_MAX_SIZE_MB` | `15` | Maximum accepted upload size in megabytes |
| `UPLOAD_ALLOWED_EXTENSIONS` | `pdf,docx,doc` | Accepted file types (PDF and DOC/DOCX only) |
| `UPLOAD_BUCKET` | `uploads` | Supabase Storage bucket (auto-created if missing) |

Uses the shared `SUPABASE_URL` / `SUPABASE_PUBLISHABLE_KEY` / `SUPABASE_DB_URL`.
See [Uploads](uploads.md) for the full feature documentation.

### Tools / OCR / ATS

| Variable | Default | Notes |
|---|---|---|
| `OCR_ENABLED` | `True` | NVIDIA vision OCR fallback for scanned PDFs / images |
| `OCR_BASE_URL` | `https://integrate.api.nvidia.com/v1` | OCR API base URL |
| `OCR_API_KEY` | *(falls back to `NVIDIA_LLM_API_KEY`)* | OCR API key |
| `OCR_MODEL` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Vision model used for OCR |
| `OCR_MAX_TOKENS` | `65536` | Completion cap per OCR request |
| `OCR_REASONING_BUDGET` | `16384` | Thinking budget for the OCR model |
| `OCR_TEMPERATURE` / `OCR_TOP_P` | `0.6` / `0.95` | OCR sampling parameters |
| `OCR_TIMEOUT` | `180` | Seconds per OCR request |
| `OCR_MIN_TEXT_CHARS` | `200` | Below this PDF text-layer length, fall back to OCR |
| `OCR_MAX_PAGES` | `6` | Maximum pages sent to OCR |
| `ATS_EXTRACT_MODEL` | *(falls back to `ANSWER_MODEL`)* | LLM used for resume profile extraction |
| `ATS_EXTRACT_MAX_TOKENS` | `2048` | Profile extraction token cap |
| `ATS_SUMMARY_MAX_TOKENS` | `400` | Document summary token cap |
| `ATS_SHORTLIST_THRESHOLD` | `70` | ATS score >= this -> `Shortlist` |
| `ATS_REVIEW_THRESHOLD` | `40` | ATS score >= this -> `Review`, else `Reject` |

See [Tools](tools.md) for the tools system and the ATS tool documentation.

### Optional / External

| Variable | Description |
|----------|-------------|
| `NVIDIA_API_KEY` | **Required.** NVIDIA API key for cloud embeddings (`integrate.api.nvidia.com`) |
| `NVIDIA_BASE_URL` | NVIDIA OpenAI-compatible embeddings endpoint (default `https://integrate.api.nvidia.com/v1`) |
| `OPENAI_API_KEY` | Only required by the unused `src/utils/config.py` `Settings` class |

## Hardcoded Values (not env-configurable)

| Value | Location | Current setting |
|-------|----------|-----------------|
| Vector DB path | `main.py`, `scripts/ingest_data.py`, `scripts/evaluate_system.py` | `./data/chroma_db` |
| Chroma collection name | `VectorStoreManager` | `rag_documents` |
| Retriever default `top_k` | `main.py` | `10` (overridable per request via `metadata.top_k`) |
| Planner temperature / max tokens / timeout | `PlannerAgent` | `0.2` / `1024` / `60 s` (+10 s hard cap, then rule-based fallback) |
| Dedup similarity threshold | `main.py` -> `ReasonerAgent` | `0.85` |
| Answer prompt language instruction | `NVIDIAAnswerAgent` system prompt | Persian/Farsi only, grounded in context |
| API prefix / port | `src/api/routes.py`, `main.py` | `/v1` / `8000` |
| Memory context window | `GatewayOrchestrator` | last `3` turns prepended |

## Model Reference

| Model | Role | Source | Size | Notes |
|-------|------|--------|------|-------|
| `nvidia/nemotron-3.5-embed-8b` | Query + document embeddings (retrieval and dedup) | NVIDIA API (cloud, OpenAI-compatible) | 8B params, hosted | 4096-dim, multilingual; `input_type=query` for searches / `passage` for documents; L2-normalized client-side |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranking (query, doc) pairs | HuggingFace | ~80 MB | Fast, MS MARCO trained |
| `mistralai/mistral-large-4-1t-a52b` | Planner + Answer LLM | NVIDIA API (cloud, OpenAI-compatible) | hosted | Structured `PlanOutput` for planning; `reasoning_effort` for answers |
| `google/gemma-2-2b-it` | Answer LLM - DISABLED legacy layer | HuggingFace (gated) | ~1.5 GB | Removed from the active path; see development.md to re-enable |

## Tuning Tips

- **Per-request top_k:** send `"metadata": {"top_k": 20}` in the `Query` to retrieve more candidates without touching config.
- **Cache:** raise `CACHE_TTL` for mostly static corpora; set `CACHE_ENABLED=False` while iterating on prompts to avoid stale answers.
- **Answer quality:** lower `TEMPERATURE` (e.g. `0.1`) for factual Q&A; raise `MAX_TOKENS` for long explanatory answers.
- **Reasoning depth:** `REASONING_EFFORT=high` gives the best quality but slower answers; use `low`/`medium` for faster responses.
- **Dedup aggressiveness:** `similarity_threshold=0.85` is passed in `main.py`; lower it (e.g. `0.8`) to merge near-duplicates more aggressively.
- **Changing the embedding model:** `EMBEDDING_MODEL` wires to both the vector store and the Reasoner (one shared client). After changing it, delete `./data/chroma_db` and re-run `scripts/ingest_data.py` - vectors from different models are incompatible. Also verify the new model is available on the NVIDIA API endpoint.
- **Conversation awareness:** `MAX_HISTORY` controls how many turns are kept; the orchestrator always prepends the last 3.