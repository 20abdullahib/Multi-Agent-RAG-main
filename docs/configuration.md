# Configuration

Every runtime knob in the Multi-Agent RAG system, where it is read, and what it does.

---

## How Configuration Is Loaded

1. `main.py` calls `load_dotenv()` at startup, loading `.env` from the project root.
2. Components read values with `os.getenv("NAME", "default")` when they are constructed in `main.py`.
3. There is also a central `Settings` class in `src/utils/config.py` (pydantic-settings). **It is not used by the running application** and requires an `openai_api_key` field that the sample `.env` does not define - importing that module raises a validation error. See [Development Guide](development.md), known issue 4.

## Environment Variables

### Planner (OpenRouter)

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `OPENROUTER_API_KEY` | `None` | OpenRouter API key. If missing, the Planner runs in rule-based mode |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible endpoint for OpenRouter |
| `PLANNER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Model ID used for planning (structured output) |

### Redis Cache

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis DSN. Note: the checked-in `.env` uses port **6381** while `docker-compose.yml` exposes **6379** - align them |
| `CACHE_TTL` | `3600` | Cache entry lifetime in seconds |
| `CACHE_ENABLED` | `True` | Master switch for caching (`True`/`False`, case-insensitive) |

### Answer Agent (local Gemma 2)

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `ANSWER_MODEL` | `google/gemma-2-2b-it` | HuggingFace model ID for the answer LLM |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `TEMPERATURE` | `0.3` | Sampling temperature (0.0-1.0) |
| `MAX_TOKENS` | `512` | `max_new_tokens` for generation |
| `USE_4BIT` | `True` | Attempt bitsandbytes 4-bit quantization. On CPU this usually fails and the code falls back to full precision |

### Embeddings and Re-ranking

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-8b` | Cloud embedding model (NVIDIA API) used by both the `VectorStoreManager` (retrieval) and the `Reasoner` (dedup). `main.py` wires it to both and shares one client |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for re-ranking |

### Memory

| Variable | Default (in code) | Description |
|----------|-------------------|-------------|
| `MAX_HISTORY` | `10` | Maximum messages kept per session (user + assistant counted together) |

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
| Planner temperature / max tokens / timeout | `PlannerAgent` | `0.2` / `200` / `30 s` |
| Dedup similarity threshold | `main.py` -> `ReasonerAgent` | `0.85` |
| Answer prompt language instruction | `LocalAnswerAgent._build_prompt` | "Keep your response in Persian/Farsi" |
| API prefix / port | `src/api/routes.py`, `main.py` | `/v1` / `8000` |
| Memory context window | `GatewayOrchestrator` | last `3` turns prepended |

## Model Reference

| Model | Role | Source | Size | Notes |
|-------|------|--------|------|-------|
| `nvidia/nemotron-3.5-embed-8b` | Query + document embeddings (retrieval and dedup) | NVIDIA API (cloud, OpenAI-compatible) | 8B params, hosted | 4096-dim, multilingual; `input_type=query` for searches / `passage` for documents; L2-normalized client-side |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranking (query, doc) pairs | HuggingFace | ~80 MB | Fast, MS MARCO trained |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Planner LLM | OpenRouter (free tier) | hosted | Returns structured `PlanOutput` JSON |
| `google/gemma-2-2b-it` | Answer LLM | HuggingFace (gated) | ~1.5 GB fp32, ~800 MB 4-bit | Multilingual, good Persian, 2.6B params |

## Tuning Tips

- **Per-request top_k:** send `"metadata": {"top_k": 20}` in the `Query` to retrieve more candidates without touching config.
- **Cache:** raise `CACHE_TTL` for mostly static corpora; set `CACHE_ENABLED=False` while iterating on prompts to avoid stale answers.
- **Answer quality:** lower `TEMPERATURE` (e.g. `0.1`) for factual Q&A; raise `MAX_TOKENS` for long explanatory answers.
- **Dedup aggressiveness:** `similarity_threshold=0.85` is passed in `main.py`; lower it (e.g. `0.8`) to merge near-duplicates more aggressively.
- **Changing the embedding model:** `EMBEDDING_MODEL` wires to both the vector store and the Reasoner (one shared client). After changing it, delete `./data/chroma_db` and re-run `scripts/ingest_data.py` - vectors from different models are incompatible. Also verify the new model is available on the NVIDIA API endpoint.
- **Conversation awareness:** `MAX_HISTORY` controls how many turns are kept; the orchestrator always prepends the last 3.