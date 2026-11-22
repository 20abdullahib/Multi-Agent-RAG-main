# Architecture

This document explains how the Multi-Agent RAG system is designed, how a request flows through the pipeline, and what contracts exist between components.

---

## 1. System Overview

The system is a **sequential four-agent pipeline** wrapped by a gateway orchestrator that adds caching and memory. Each agent implements one responsibility and communicates through a shared, mutable context dictionary plus standardized Pydantic models.

```
                          +------------------------------+
                          |          USER QUERY          |
                          |  {user_id, session_id, text} |
                          +---------------+--------------+
                                          |
                                          v
             +-------------------------------------------------------+
             |          GATEWAY ORCHESTRATOR (orchestrator.py)       |
             |  1. Redis cache check (per-user, normalized key)      |
             |  2. Prepend conversation memory (last 3 turns)        |
             +---------------------------+---------------------------+
                                         |
             +---------------------------+---------------------------+
             |                    AGENT PIPELINE                     |
             |                                                       |
             |  +-----------+   +-----------+   +-----------+        |
             |  | RETRIEVER |-->|  PLANNER  |-->| REASONER  |        |
             |  | NVIDIA    |   | Mistral   |   | NVIDIA    |        |
             |  | ChromaDB  |   | NVIDIA API|   | X-Encoder |        |
             |  | top-10    |   | how many  |   | dedup ->  |        |
             |  | docs      |   | docs?     |   | rerank -> |        |
             |  |           |   |           |   | merge     |        |
             |  +-----------+   +-----------+   +-----------+        |
             |                          |                            |
             |                          v                            |
             |                  +---------------+                    |
             |                  |    ANSWER     |                    |
             |                  | NVIDIA Mistral|                    |
             |                  | cloud, Persian|                    |
             |                  +-------+-------+                    |
             +--------------------------+----------------------------+
                                        |
                                        v
                        +-------------------------------+
                        |  store turn in memory         |
                        |  cache response (TTL 3600s)   |
                        +-------------------------------+
```

## 2. Component Map

| Component | File | Role |
|-----------|------|------|
| `GatewayOrchestrator` | `src/core/orchestrator.py` | Sequences agents, cache check, memory prepend/store, error handling |
| `RetrieverAgent` | `src/agents/retriever_agent.py` | Embeds the query (cloud) and runs semantic search on ChromaDB |
| `PlannerAgent` | `src/agents/planner_agent.py` | Decides how many of the retrieved docs are actually needed (LLM, rule-based fallback) |
| `ReasonerAgent` | `src/agents/reasoner_agent.py` | Filters to N docs, deduplicates semantically, re-ranks with a cross-encoder, merges context |
| `NVIDIAAnswerAgent` | `src/agents/answer_agent_nvidia.py` | Generates the final answer with the NVIDIA cloud model (Persian) |
| `VectorStoreManager` | `src/core/vector_store.py` | Persistent ChromaDB wrapper (add/search/count) |
| `NVIDIAEmbeddings` | `src/core/embeddings.py` | Cloud embedding client (NVIDIA API) shared by retrieval and dedup |
| `RedisCache` | `src/cache/redis_client.py` | Query -> response cache with per-user keys and TTL |
| `ConversationMemory` | `src/memory/conversation_memory.py` | Per-session chat history (in-process) |
| API routes | `src/api/routes.py` | `/v1/chat`, `/v1/chat/stream` (SSE), `/v1/health` |
| SSE utilities | `src/api/streaming.py` | Wraps an async generator into `text/event-stream` |
| Schemas | `src/models/schemas.py` | `Query`, `Document`, `Context`, `MemoryEntry`, `PlanOutput`, `AgentResponse` |
| Evaluator | `src/evaluation/metrics.py` | Precision@k / Recall@k / MRR / Hit Rate |
| Web console | `frontend/` | Static SPA at `/`: embeddings tester, chat, system status |

## 3. Request Lifecycle (step by step)

1. **Client** sends `POST /v1/chat` with a `Query` (`user_id`, `session_id`, `text`, optional `metadata`).
2. **Cache check** - if Redis is enabled, the orchestrator looks up the *original* query text (whitespace-normalized) keyed per user. A hit returns the cached `AgentResponse` immediately; the pipeline is skipped.
3. **Memory prepend** - if the session has history, the last 3 turns are formatted as `Previous conversation: ...` and prepended: `"{context}\n\nUser: {original text}"`. Downstream agents (including the Retriever) see this enriched text, so conversation context influences retrieval.
4. **Retriever** - embeds the (possibly enriched) query with the cloud embedding model and searches ChromaDB for the top-K documents (`top_k` from `query.metadata`, default 10). Results are written to `shared_context["retrieved_docs"]`.
5. **Planner** - reads the retrieved docs. With an API key it asks the Nemotron LLM (structured output, `temperature=0.2`, `max_tokens=200`, 30 s timeout) to output a `PlanOutput`; otherwise it applies length heuristics. The decision is written to `shared_context["num_docs_needed"]`.
6. **Reasoner** - keeps only the top `num_docs_needed` docs, removes semantic duplicates (cosine > 0.85 on normalized cloud-embedding vectors), re-scores survivors with the cross-encoder, sorts them, and merges the text into `[Document i]: ...` blocks inside a `Context` object.
7. **Answer** - builds an NVIDIA chat prompt (system rules + merged context; instruction: answer **only** from the context, reply in Persian) and generates up to `MAX_TOKENS` new tokens.
8. **Memory store** - the original query (without context) and the final answer are appended to the session history (trimmed to `MAX_HISTORY`).
9. **Cache store** - the serialized `AgentResponse` is cached under the original query text with the configured TTL.
10. **Response** - the final `AgentResponse` is returned as JSON.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI /v1/chat
    participant G as GatewayOrchestrator
    participant R as RedisCache
    participant M as ConversationMemory
    participant RT as RetrieverAgent
    participant P as PlannerAgent
    participant RS as ReasonerAgent
    participant AN as AnswerAgent
    C->>A: POST /v1/chat (Query)
    A->>G: run(query)
    G->>R: get(query, user_id)
    alt cache HIT
        R-->>G: cached AgentResponse
        G-->>A: return cached
    else cache MISS
        G->>M: get_context(session_id, 3)
        M-->>G: recent turns (optional)
        G->>RT: process(query, shared_context)
        RT-->>G: docs + metadata
        G->>P: process(query, shared_context)
        P-->>G: PlanOutput(num_docs_needed)
        G->>RS: process(query, shared_context)
        RS-->>G: Context(combined_text)
        G->>AN: process(query, shared_context)
        AN-->>G: AgentResponse(answer text)
        G->>M: add(user + assistant turns)
        G->>R: set(query, response, TTL)
    end
    G-->>A: AgentResponse
    A-->>C: 200 JSON
```

## 4. Shared-Context Contract

Agents exchange state through a mutable `dict` passed as `shared_context`. After each stage the orchestrator also merges the stage's `metadata` into it.

| Key | Written by | Type | Consumed by |
|-----|-----------|------|-------------|
| `retrieved_docs` | Retriever | `list[dict]` (Document dumps) | Planner, Reasoner |
| `retrieval_scores` | Retriever | `dict[id, score]` | (diagnostics) |
| `num_docs_needed` | Planner | `int` (0-10) | Reasoner |
| `planner_reasoning` | Planner | `str` | logging / monitoring |
| `planner_decision_source` | Planner | `"llm" \| "rule_based"` | monitoring |
| `final_context` | Reasoner | `dict` (Context dump incl. `combined_text`) | Answer |
| `final_docs` | Reasoner | `list[dict]` - **note:** the orchestrator's metadata merge afterwards overwrites this with an `int` count; readers should use `final_context` (see [Development Guide](development.md)) | - |

Metadata keys merged from agent responses: `num_retrieved`, `top_k_used`, `vector_db_count`, `decision_source`, `total_retrieved`, `initial_docs`, `filtered_to`, `deduped_to`, `final_docs`, `context_tokens`.

## 5. Data Model Flow

```
Query (user input)
  └─> Retriever ──> list[Document]            (id, text, metadata, score = 1 - distance)
        └─> Planner ──> PlanOutput            (num_docs_needed, reasoning, filters, decision_source)
              └─> Reasoner ──> Context        (documents, combined_text, total_tokens_estimate)
                    └─> Answer ──> str        (final answer text)
                          └─> AgentResponse   (agent_name, success, data, error, metadata)
```

Every stage returns the same envelope, `AgentResponse`, so the orchestrator can uniformly check `success` and short-circuit on failure.

## 6. Failure Handling

| Failure | Behavior |
|---------|----------|
| Any agent raises / returns `success=False` | Orchestrator stops the pipeline immediately and returns that error response to the client |
| Redis unreachable at startup | Cache auto-disables (`enabled=False`); API continues |
| Redis fails during a get/set | Logged warning, treated as cache miss / skipped |
| No `NVIDIA_LLM_API_KEY`, LLM timeout, or unparsable reply | Planner falls back to deterministic rule-based planning (`decision_source="rule_based"`) |
| NVIDIA chat call fails or exceeds the hard cap | Answer agent returns `success=False`; an empty generation becomes the fixed Persian apology |
| Empty answer generated | Replaced with a fixed Persian apology message |
| Vector store empty | Retriever returns `[]`; Planner sets `num_docs_needed=0`; Answer replies there is no information |
| Orchestrator crash | Caught, returns `AgentResponse(agent_name="Gateway", success=False, error=...)` |

## 7. Concurrency Model

- FastAPI + Uvicorn: a single async event loop.
- Blocking stages are offloaded with `asyncio.to_thread`: embedding + vector search (Retriever), dedup embeddings + rerank (Reasoner). Embedding calls are now network I/O against the NVIDIA API.
- The Answer agent runs the NVIDIA chat call in a worker thread (`asyncio.to_thread`) with a hard `asyncio.wait_for` cap, so the event loop is never blocked and requests cannot hang forever.
- Conversation memory is plain in-process state (no locks); safe under Uvicorn's default single worker.

## 8. Design Decisions and Trade-offs

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| Sequential pipeline (no LangGraph yet) | Simple, debuggable, deterministic ordering | No parallelism between stages |
| Planner decides doc count | Saves answer tokens and reduces noise | Extra network hop (mitigated by free model + fallback) |
| Rule-based planner fallback | Zero-cost availability | Less nuanced doc-count decisions |
| Two-stage ranking (embedding + cross-encoder) | Cross-encoders are far more accurate on (query, doc) pairs | Extra CPU latency per doc |
| Cloud embeddings (NVIDIA API) | No local embedding model; shared client; fast startup | Retrieval/dedup depend on network + NVIDIA rate limits |
| Cloud answer model (NVIDIA Mistral) | No local downloads; strong reasoning via `reasoning_effort` | Latency + API cost; cloud dependency |
| Cache keyed on raw (normalized) query text per user | Simple, high hit rate for repeated questions | No semantic similarity matching; memory context not part of the key |
| Memory prepended to the query text | Simple way to give retrieval conversational awareness | Enriched text can dilute the embedding signal |
| Persistent ChromaDB on disk | Zero-setup, survives restarts | Single-node only; no built-in auth |