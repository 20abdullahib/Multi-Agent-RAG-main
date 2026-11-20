# Project Structure

Annotated map of the repository. Empty placeholder files are marked.

```
Multi-Agent-RAG/
|
|-- main.py                          # Application entry point: logging, .env, FastAPI app (v1.0.0),
|                                    #   builds VectorStore -> 4 agents -> cache/memory -> orchestrator,
|                                    #   injects it into routes, defines /health and /, runs Uvicorn :8000
|
|-- requirements.txt                 # Full dependency freeze (UTF-16 encoded; pip reads the BOM)
|-- Dockerfile                       # (EMPTY - placeholder; no app image yet)
|-- docker-compose.yml               # redis:7-alpine on 6379, named volume redis_data, restart policy
|-- .env                             # Local config incl. OpenRouter key (NEVER commit real keys)
|-- .gitignore                       # Python, IDE, env, data, model caches (UTF-16 encoded)
|-- test_gemma_local.py              # Manual smoke test for local Gemma 2 2B (pipeline + AutoModel fallback)
|-- test_openrouter.py               # Misnamed: actually defines PersianPhiAnswerAgent,
|                                    #   an experimental alternative answer agent (not wired into main.py)
|
|-- frontend/                        # Web console (vanilla HTML/CSS/JS, no build step)
|   |-- index.html                   # Tabs: Embeddings / Chat / System
|   |-- styles.css                   # Dark theme styling
|   `-- app.js                       # Fetch calls, vector canvas, cosine similarity
|
|-- src/
|   |-- __init__.py
|   |
|   |-- agents/
|   |   |-- __init__.py              # exports BaseAgent
|   |   |-- base.py                  # BaseAgent ABC: async process(query, shared_context) -> AgentResponse
|   |   |-- retriever_agent.py       # Cloud-embedding semantic search over ChromaDB (top_k=10 default)
|   |   |-- planner_agent.py         # Nemotron structured-output planning + rule-based fallback
|   |   |-- reasoner_agent.py        # filter -> dedup(cosine>0.85) -> cross-encoder rerank -> merge
|   |   |-- answer_agent_local.py    # Gemma 2 2B local generation, Persian prompt, fallbacks, chunked stream
|   |   `-- mock_agents.py           # MockRetriever/Planner/Reasoner/Answer for flow testing
|   |
|   |-- api/
|   |   |-- __init__.py
|   |   |-- routes.py                # /v1/chat, /v1/chat/stream (SSE), /v1/health; set_orchestrator DI
|   |   `-- streaming.py             # create_sse_stream: {"chunk": ..., "done": false} events
|   |
|   |-- cache/
|   |   |-- __init__.py
|   |   `-- redis_client.py          # RedisCache: per-user keys, TTL, graceful disable
|   |
|   |-- core/
|   |   |-- __init__.py
|   |   |-- orchestrator.py          # GatewayOrchestrator: cache -> memory -> 4 stages -> memory -> cache
|   |   |-- vector_store.py          # VectorStoreManager: persistent ChromaDB + cloud embeddings
|   |   |-- embeddings.py            # HFInferenceEmbeddings: cloud embeddings (HF Inference API)
|   |   `-- reranker.py              # (EMPTY - reserved)
|   |
|   |-- evaluation/
|   |   |-- __init__.py              # (EMPTY)
|   |   `-- metrics.py               # RAGEvaluator: Precision@k, Recall@k, MRR, Hit Rate
|   |
|   |-- memory/
|   |   |-- __init__.py
|   |   |-- conversation_memory.py   # In-process per-session history (max 10), get_context formatting
|   |   |-- session.py               # (EMPTY - reserved)
|   |   `-- long_term.py             # (EMPTY - reserved)
|   |
|   |-- models/
|   |   |-- __init__.py              # exports Query, Document, Context, MemoryEntry, AgentResponse
|   |   `-- schemas.py               # + PlanOutput; all Pydantic v2 contracts
|   |
|   `-- utils/
|       |-- __init__.py
|       `-- config.py                # Settings (pydantic-settings). UNUSED at runtime;
|                                    #   requires openai_api_key -> import fails without it
|
|-- scripts/
|   |-- ingest_data.py               # Idempotent ingestion of 6 Persian/English sample docs
|   |-- generate_test_dataset.py     # 28 seed queries -> variations -> 100 saved to data/test_dataset.json
|   `-- evaluate_system.py           # End-to-end eval; creates 10-query fallback dataset; saves metrics
|
|-- tests/
|   |-- __init__.py
|   `-- test_models.py               # pytest: Query + AgentResponse schema behavior (2 tests)
|
`-- data/                            # gitignored artifacts
    |-- chroma_db/                   # Persistent ChromaDB store (collection rag_documents)
    |-- test_dataset.json            # Eval dataset (currently the 10-query fallback)
    `-- evaluation_results.json      # Latest metrics + per-query results

# Not tracked / local only: .idea/, .venv/, __pycache__/
```

## Module Dependency Sketch

```
main.py
  |-- src.core.vector_store.VectorStoreManager
  |-- src.core.embeddings.HFInferenceEmbeddings
  |-- src.core.orchestrator.GatewayOrchestrator
  |     |-- src.agents.*           (4 agents + BaseAgent contract)
|     |-- src.cache.redis_client.RedisCache
|     `-- src.memory.conversation_memory.ConversationMemory
  |-- src.api.routes (router + set_orchestrator + set_embeddings)
  |-- frontend/       (static web console mounted at "/")
  `-- src.models.schemas           (shared contracts everywhere)

scripts/*  ->  sys.path.append(root)  ->  reuse src.* directly
tests/test_models.py  ->  src.models
```