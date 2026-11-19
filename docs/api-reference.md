# API Reference

Base URL: `http://localhost:8000` (Uvicorn binds `0.0.0.0:8000`).
Interactive OpenAPI docs: <http://localhost:8000/docs>

There is **no authentication** on the API - see the [Deployment](deployment.md) checklist before exposing it publicly.

---

## Endpoint Summary

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Welcome message + feature list |
| `GET` | `/health` | Full system status (DB, agents, cache, memory) |
| `POST` | `/v1/chat` | Run the full RAG pipeline, JSON response |
| `POST` | `/v1/chat/stream` | Run the pipeline, stream the answer via SSE |
| `GET` | `/v1/health` | Lightweight API-level health probe |

---

## GET /

```json
{
  "message": "Welcome to the Multi-Agent RAG System!",
  "docs_url": "/docs",
  "health_url": "/health",
  "version": "1.0.0",
  "features": [
    "Retriever (Qwen3-Embedding Cloud)",
    "Planner (Nemotron 3 Ultra)",
    "Reasoner (Cloud Embeddings + Cross-Encoder)",
    "Answer (Gemma 2 2B - Local)",
    "Redis Cache",
    "Conversation Memory",
    "SSE Streaming",
    "Evaluation Framework"
  ]
}
```

## GET /health

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "message": "Multi-Agent RAG is ready! (All features complete)",
  "vector_db_path": "data/chroma_db",
  "vector_db_documents": 6,
  "answer_model": "google/gemma-2-2b-it",
  "device": "cpu",
  "cache_enabled": true,
  "cache_stats": { "enabled": true },
  "memory_stats": { "sessions": 1, "total_messages": 4, "max_history": 10 },
  "agents": {
    "retriever": "Retriever_Cloud",
    "planner": "Planner_Nemotron3",
    "reasoner": "Reasoner_Cloud_CrossEncoder",
    "answer": "Answer_Gemma2_Local"
  }
}
```

---

## POST /v1/chat

Runs the complete pipeline (cache -> memory -> Retriever -> Planner -> Reasoner -> Answer -> memory -> cache) and returns the final `AgentResponse`.

### Request body (`Query`)

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `user_id` | string | yes | Unique user identifier (used as part of the cache key) |
| `session_id` | string | yes | Chat session identifier (used by conversation memory) |
| `text` | string | yes | The user question |
| `metadata` | object | no | Free-form flags. Supported key: `top_k` (int) to override the retriever default of 10 |

### Example

```bash
curl -X POST http://localhost:8000/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user_1",
    "session_id": "sess_1",
    "text": "What is RAG?",
    "metadata": {"top_k": 10}
  }'
```

### Success response (200)

```json
{
  "agent_name": "Answer_Gemma2_Local",
  "success": true,
  "data": "RAG (Retrieval-Augmented Generation) ...",
  "error": null,
  "metadata": {
    "source": "gemma_2",
    "model": "google/gemma-2-2b-it",
    "response_length": 245,
    "mode": "local_llm"
  }
}
```

### Pipeline error response (HTTP 200, `success=false`)

Agent-level failures are returned with status 200 and `success: false` - check the flag:

```json
{
  "agent_name": "Retriever_Cloud",
  "success": false,
  "data": null,
  "error": "Retrieval failed: ...",
  "metadata": {}
}
```

---

## POST /v1/chat/stream

Same request body as `/v1/chat`. The response is a `text/event-stream` of Server-Sent Events.

Event format (each event is a JSON object on a `data:` line):

```
data: {"chunk": "RAG (Retriev", "done": false}

data: {"chunk": "al-Augmented ", "done": false}

data: {"chunk": "", "done": true}
```

- Chunks are yielded in ~10-character pieces.
- The final event always has `"done": true`.
- On pipeline errors the stream emits a `⚠️ Error: ...` chunk.

```bash
curl -N -X POST http://localhost:8000/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_1", "session_id": "sess_1", "text": "What is RAG?"}'
```

> **Behavior caveat:** the endpoint first runs the entire pipeline (for cache/memory bookkeeping) and *then* re-generates an answer with an **empty context** to stream it. The streamed text therefore differs from the `/v1/chat` answer. See [Development Guide](development.md), known issue 7.

---

## GET /v1/health

```json
{
  "status": "healthy",
  "orchestrator_initialized": true,
  "cache_enabled": true
}
```

---

## Error Responses

| Status | When |
|--------|------|
| `503 Service Unavailable` | `detail: "Gateway orchestrator is not initialized..."` - the routes were registered but startup injection failed |
| `422 Unprocessable Entity` | Request body does not match the `Query` schema (missing `user_id`, `session_id`, or `text`) |
| `200` with `success=false` | Pipeline/agent-level errors (see above) |

---

## Pydantic Schemas (all defined in `src/models/schemas.py`)

### Query (API input)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `user_id` | `str` | required | Unique user identifier |
| `session_id` | `str` | required | Chat session identifier |
| `text` | `str` | required | The user prompt/question |
| `metadata` | `Dict[str, Any]` | `{}` | Extra flags (e.g. `top_k`) |

### Document

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `id` | `str` | required | Unique document ID |
| `text` | `str` | required | Document content |
| `metadata` | `Dict[str, Any]` | `{}` | Source, category, etc. |
| `score` | `float \| null` | `null` | Similarity (retrieval) or cross-encoder score |

### Context

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `documents` | `List[Document]` | `[]` | Final selected documents |
| `combined_text` | `str` | `""` | Merged text for the LLM prompt |
| `total_tokens_estimate` | `int \| null` | `null` | Rough token count (`chars // 4`) |

### PlanOutput (Planner contract)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_docs_needed` | `int` (0-10) | `3` | Documents to keep; 0 = none available |
| `reasoning` | `str` | `""` | Why this number was chosen |
| `filters` | `Dict[str,str] \| null` | `null` | Reserved for future metadata filters |
| `decision_source` | `str` | `"rule_based"` | `"llm"` or `"rule_based"` |

### MemoryEntry

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `key` | `str` | required | e.g. `user_id:summary` |
| `value` | `Any` | required | Stored data |
| `memory_type` | `str` | required | `conversation`, `session`, or `long_term` |
| `timestamp` | `datetime` | now | Entry creation time |

### AgentResponse (universal output envelope)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `agent_name` | `str` | required | Producing agent (or `Gateway`) |
| `success` | `bool` | required | Execution result |
| `data` | `Any \| null` | `null` | Docs list, PlanOutput, Context, or final text |
| `error` | `str \| null` | `null` | Error message when `success=false` |
| `metadata` | `Dict[str, Any]` | `{}` | Timings, counts, `decision_source`, ... |