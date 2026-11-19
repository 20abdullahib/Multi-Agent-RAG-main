# Core Components

Reference for the infrastructure modules that surround the agents.

---

## GatewayOrchestrator (`src/core/orchestrator.py`)

The pipeline entry point. Constructed in `main.py` with all four agents plus the optional cache and memory, then injected into the API routes via `set_orchestrator(...)`.

**`async run(query: Query) -> AgentResponse`** - the full lifecycle:

1. Cache lookup (`rag:cache:{user_id}:{normalized query}`) - on hit, return the stored `AgentResponse`.
2. Memory context: format the last 3 turns and prepend them to the query text.
3. Execute stages; after each successful stage, merge the stage `metadata` into `shared_context`; on the first failed stage, return its error response immediately.
4. On success: append the user turn (original text) and assistant turn to memory; cache the serialized response.
5. Any unexpected exception is caught and returned as `AgentResponse(agent_name="Gateway", success=False)`.

**Helper methods:**

| Method | Returns | Notes |
|--------|---------|-------|
| `get_memory_stats()` | `memory.stats()` | Sessions, total messages, max history |
| `get_cache_stats()` | `cache.stats()` | Enabled flag |
| `clear_memory(session_id=None)` | `bool` | Clears one session; clearing **all** sessions is not supported and returns `False` |
| `clear_cache()` | `bool` | Deletes all `rag:cache:*` keys |

---

## VectorStoreManager (`src/core/vector_store.py`)

LangChain `Chroma` wrapper around a persistent ChromaDB client.

**Constructor:** `VectorStoreManager(persist_directory="./data/chroma_db", model_name="Qwen/Qwen3-Embedding-0.6B", collection_name="rag_documents", reset_db=False)`

**Internals:**

- `reset_db=True` deletes the directory (`shutil.rmtree`) before opening - destructive.
- Embeddings via `HFInferenceEmbeddings` (`src/core/embeddings.py`): cloud calls to the HuggingFace Inference API (`Qwen/Qwen3-Embedding-0.6B`, provider `hf-inference`), L2-normalized client-side (1024-dim). Requires `HF_TOKEN`.
- `chromadb.PersistentClient` with `anonymized_telemetry=False`; data survives restarts.
- `db_path` property kept for backward compatibility (returns `persist_directory`).

**Methods:**

| Method | Description |
|--------|-------------|
| `add_documents(list[dict])` | Each dict: `{"id", "text", "metadata"}`; the id is stored in Chroma metadata |
| `search(query_text, top_k=10)` | `similarity_search_with_score`; converts distance to a similarity score `1 - distance`; returns `Document` models |
| `count()` | Number of vectors in the collection (0 on error) |
| `as_langchain_retriever(search_kwargs=None)` | LangChain retriever view (default `k=10`) |

> The `score = 1 - distance` conversion assumes the store's distance metric behaves like a distance on normalized vectors (cosine distance). Treat scores as relative, not absolute probabilities.

---

## RedisCache (`src/cache/redis_client.py`)

Simple query->response cache built on `redis-py`.

- **Connection:** `redis.from_url(redis_url, decode_responses=True)` + `ping()` at init. Any failure logs a warning and sets `enabled=False` (the whole system keeps running cacheless).
- **Key format:** `rag:cache:{user_id}:{normalized query}` where normalization collapses whitespace ("  What\n is RAG? " == "What is RAG?").
- **TTL:** `CACHE_TTL` (default 3600 s), stored with `SETEX`.

| Method | Description |
|--------|-------------|
| `get(query, user_id)` | JSON-decoded cached `AgentResponse` or `None` |
| `set(query, response, user_id, ttl=None)` | Serializes with `ensure_ascii=False` |
| `invalidate(query, user_id)` | Deletes a single key |
| `clear()` | Deletes all keys matching `rag:cache:*` (uses `KEYS` - fine for small deployments, prefer `SCAN` in production) |

---

## ConversationMemory (`src/memory/conversation_memory.py`)

Per-session chat history, **in-process only** (lost on restart, not shared between workers).

- Storage: `defaultdict(list)` of `{role, content, timestamp, metadata}` dicts.
- `add(session_id, role, content)` appends and trims to `max_history` (default 10).
- `get_context(session_id, limit=3)` formats recent turns:

```
Previous conversation:
[person emoji] User: What is RAG?
[robot emoji]  Assistant: RAG is ...
```

- `stats()` returns `{sessions, total_messages, max_history}` (shown in `/health`).

---

## Reserved Placeholder Modules (currently empty)

| File | Intended purpose |
|------|------------------|
| `src/core/embeddings.py` | **Implemented:** `HFInferenceEmbeddings` - cloud embeddings via the HF Inference API (InferenceClient primary, OpenAI-compatible router fallback) |
| `src/core/reranker.py` | Standalone re-ranker (currently inside `ReasonerAgent`) |
| `src/memory/session.py` | Session-scoped memory backend |
| `src/memory/long_term.py` | Long-term memory (e.g. summaries per user) |
| `Dockerfile` | Application container image |
| `src/evaluation/__init__.py` | Empty package init |

See the [Development Guide](development.md) for how to fill these in.