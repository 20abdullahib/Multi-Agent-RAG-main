# API Reference

Base URL: `http://localhost:8000` (Uvicorn binds `0.0.0.0:8000`).
Interactive OpenAPI docs: <http://localhost:8000/docs>

There is **no authentication** on the API - see the [Deployment](deployment.md) checklist before exposing it publicly.

---

## Endpoint Summary

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Web console (embeddings tester, chat, system) |
| `GET` | `/health` | Full system status (DB, agents, cache, memory) |
| `POST` | `/v1/embed` | Generate embeddings for a text or a batch |
| `GET` | `/v1/embed/info` | Embedding model info (web console probe) |
| `POST` | `/v1/chat` | Run the full RAG pipeline, JSON response |
| `POST` | `/v1/chat/stream` | Run the pipeline, stream the answer via SSE |
| `GET` | `/v1/health` | Lightweight API-level health probe |

---

## Web Console (GET /)

`http://localhost:8000/` serves a built-in web console (vanilla HTML/CSS/JS in `frontend/`, mounted via `StaticFiles` in `main.py`):

- **Embeddings tab** - type any sentence/paragraph and generate its embedding: model, provider, dimensions, latency, L2 norm, a canvas visualization of the first 64 dimensions, cosine-similarity compare for two texts, and copy-JSON
- **Chat tab** - quick test of the full RAG pipeline (`POST /v1/chat`)
- **System tab** - `/health`, `/v1/embed/info`, and the endpoint list

The old JSON welcome payload was removed; machine-readable info lives in `/health` and `/v1/embed/info`.

## POST /v1/embed

Generates embeddings with the cloud model (`nvidia/nemotron-3.5-embed-8b` via the NVIDIA API). Supports a single text or a batch (sent as sequential requests).

Request:

```json
{ "text": "Today is a sunny day and I will get some ice cream." }
```

or batch:

```json
{ "texts": ["first text", "second text"] }
```

Response (200):

```json
{
  "model": "nvidia/nemotron-3.5-embed-8b",
  "provider": "nvidia",
  "dimensions": 4096,
  "count": 1,
  "normalized": true,
  "latency_ms": 412,
  "embeddings": [[0.0123, -0.0456, "... 4096 floats"]]
}
```

```bash
curl -X POST http://localhost:8000/v1/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "What is RAG?"}'
```

## GET /v1/embed/info

```json
{ "ready": true, "model": "nvidia/nemotron-3.5-embed-8b", "provider": "nvidia", "normalized": true }
```

## GET /health

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "message": "Multi-Agent RAG is ready! (All features complete)",
  "vector_db_path": "data/chroma_db",
  "vector_db_documents": 6,
  "answer_model": "mistralai/mistral-large-4-1t-a52b",
  "device": "cpu",
  "cache_enabled": true,
  "cache_stats": { "enabled": true },
  "memory_stats": { "sessions": 1, "total_messages": 4, "max_history": 10 },
  "agents": {
    "retriever": "Retriever_Cloud",
    "planner": "Planner_NVIDIA",
    "reasoner": "Reasoner_Cloud_CrossEncoder",
    "answer": "Answer_NVIDIA_Mistral"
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
  "agent_name": "Answer_NVIDIA_Mistral",
  "success": true,
  "data": "RAG (Retrieval-Augmented Generation) ...",
  "error": null,
  "metadata": {
    "source": "nvidia_mistral",
    "model": "mistralai/mistral-large-4-1t-a52b",
    "response_length": 245,
    "mode": "cloud_llm"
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

## Uploads (CV / resume) - `/v1/uploads`

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/v1/uploads` | Multipart upload (`file`, optional `kind`, default `resume`). Extension must be in `UPLOAD_ALLOWED_EXTENSIONS` (default `pdf,docx,doc`); size <= `UPLOAD_MAX_SIZE_MB` (default 15 MB). Errors: `400` bad type, `413` too large, `503` not initialized, `502` storage failure |
| `GET` | `/v1/uploads` | List the user's uploaded files (newest first) |
| `GET` | `/v1/uploads/{id}/download` | Proxy-download one uploaded file (`404` if unknown id) |
| `DELETE` | `/v1/uploads/{id}` | Delete the storage object + metadata row |

Success response (200) for the upload - the `uploaded_files` row plus `public_url`:

```json
{
  "id": 1,
  "user_id": "local-user",
  "filename": "omar_cv.pdf",
  "storage_path": "local-user/20261128120000_a1b2c3d4_omar_cv.pdf",
  "mime_type": "application/pdf",
  "size_bytes": 219541,
  "kind": "resume",
  "created_at": "2026-11-28T12:00:00.312+00:00",
  "public_url": "https://<project>.supabase.co/storage/v1/object/public/uploads/..."
}
```

`POST /v1/chat/message` accepts an optional `attachment_file_id` (an id from
`GET /v1/uploads`): the stored user message gets an `attachment` (filename) and
the model is told about the file. See [Uploads](uploads.md).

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
| `502 Bad Gateway` | `/v1/embed`: the NVIDIA API call failed after retries (network, 401, or 429) |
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