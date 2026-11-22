# Agents

All agents extend `BaseAgent` and follow one contract. This page documents each agent's behavior, inputs, outputs, and fallbacks.

---

## The BaseAgent Contract (`src/agents/base.py`)

```python
class BaseAgent(ABC):
    def __init__(self, name: str): ...

    @abstractmethod
    async def process(
        self,
        query: Query,
        shared_context: Optional[Dict[str, Any]] = None
    ) -> AgentResponse: ...

    async def __call__(self, query, shared_context=None):   # convenience
        return await self.process(query, shared_context)
```

Rules every agent follows:

1. Accept the standard `Query` plus a mutable `shared_context` dict.
2. Read what it needs from `shared_context`, write its results back into it.
3. **Always** return an `AgentResponse` - errors are returned, never raised (the orchestrator short-circuits on `success=False`).
4. Wrap the whole body in `try/except` and log with `logger.exception` on crashes.

## Shared-Context Keys

| Key | Producer | Consumer | Type |
|-----|----------|----------|------|
| `retrieved_docs` | Retriever | Planner, Reasoner | `list[dict]` |
| `retrieval_scores` | Retriever | - | `dict[str, float]` |
| `num_docs_needed` | Planner | Reasoner | `int` |
| `planner_reasoning` | Planner | logging | `str` |
| `planner_decision_source` | Planner | monitoring | `str` |
| `final_context` | Reasoner | Answer | `dict` (Context dump) |
| `final_docs` | Reasoner | - (overwritten to `int` by the metadata merge; see [Development Guide](development.md)) | - |

---

## RetrieverAgent (`src/agents/retriever_agent.py`)

**Purpose:** semantic search over the persistent ChromaDB store.

**Constructor:** `RetrieverAgent(name, vector_store: VectorStoreManager, default_top_k: int = 10)`

**Process:**

1. Resolve `top_k` from `query.metadata.get("top_k", self.default_top_k)`.
2. Run `vector_store.search(query.text, top_k)` **in a worker thread** (`asyncio.to_thread`) so the embedding computation does not block the event loop.
3. Write `retrieved_docs` (as dicts) and `retrieval_scores` into `shared_context`.

**Response metadata:** `num_retrieved`, `top_k_used`, `vector_db_count`.

**Edge cases:** empty store returns `[]` (the vector store logs a warning); any exception returns `success=False` with `"Retrieval failed: ..."`.

---

## PlannerAgent (`src/agents/planner_agent.py`)

**Purpose:** decide the **minimum** number of retrieved documents the Answer agent needs, to save tokens and reduce noise.

**Constructor:** `PlannerAgent(name, api_key=None, base_url=None, model_name="mistralai/mistral-large-4-1t-a52b", temperature=0.2, max_tokens=1024, reasoning_effort="low", timeout=60)` - key/URL default to `NVIDIA_LLM_API_KEY` / `NVIDIA_BASE_URL`

**LLM mode** (when an API key is present):

- Uses the OpenAI SDK directly (JSON structured-output prompt, no LangChain - see the Python 3.14 note in [Development Guide](development.md)): `temperature=0.2`, `max_tokens=1024`, `reasoning_effort="low"`, `timeout=60`, hard cap +10 s.
- Binds structured output: `self.llm.with_structured_output(PlanOutput)` - no manual JSON parsing.
- Prompt: a system message describing the planning rules (simple questions -> 1-2 docs, analytical -> 4-6, never > 10) plus a human message containing the query, the total retrieved count, and the **top 5 document snippets truncated to 200 chars each** (token saving).
- Safety clamp after generation: `num_docs_needed = max(0, min(num_docs_needed, total_retrieved))` and `decision_source="llm"`.

**Rule-based fallback** (`_rule_based_plan`), used when there is no key, no LLM, or the LLM call fails:

| Condition | Docs kept | Reasoning |
|-----------|-----------|-----------|
| 0 documents retrieved | `0` | Nothing available |
| `len(query.text) < 30` | `min(2, n)` | Short, simple query |
| `len(query.text) > 150` | `min(6, n)` | Long, complex query |
| otherwise | `min(3, n)` | Default |

(at least 1 doc is kept whenever `n > 0`; `decision_source="rule_based"`)

**Writes to shared context:** `num_docs_needed`, `planner_reasoning`, `planner_decision_source`.

**Response metadata:** `decision_source`, `total_retrieved`, `num_docs_needed`.

---

*Continued in the next section: ReasonerAgent, NVIDIAAnswerAgent, mock agents, and how to add your own agent.*
---

## ReasonerAgent (`src/agents/reasoner_agent.py`)

**Purpose:** turn a raw retrieval list into a small, diverse, precisely-ranked context.

**Constructor:** `ReasonerAgent(name, embeddings=None, embedding_model_name="nvidia/nemotron-3.5-embed-8b", cross_encoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", similarity_threshold=0.85)` - `embeddings` accepts a shared `NVIDIAEmbeddings` instance (cloud, NVIDIA API)

**Process (4 sub-steps):**

1. **Filter** - keep only the first `num_docs_needed` documents (clamped to the list length).
2. **Deduplicate** (`_deduplicate_documents`, run in a worker thread):
   - Drop exact duplicates by ID.
   - Sort by score descending (higher-quality docs are preferred).
   - Encode all texts with the cloud embeddings client (L2-normalized, cosine-ready; one API call per batch).
   - Greedy pass: keep a doc only if its cosine similarity to every already-kept doc is **<= 0.85**.
3. **Re-rank** (`_rerank_documents`, worker thread):
   - Build `[query, doc.text]` pairs and score them with the cross-encoder.
   - Overwrite each doc's `score` with the cross-encoder score and sort descending.
4. **Merge** - build the final `Context`: each doc rendered as `[Document i]:\n{text}\n\n`, `combined_text` stripped, `total_tokens_estimate = len(combined_text) // 4`.

**Writes to shared context:** `final_context` (Context dump) and `final_docs`.

**Response metadata:** `initial_docs`, `filtered_to`, `deduped_to`, `final_docs` (count), `context_tokens`.

**Edge cases:** no docs in shared context -> returns an empty `Context` with `success=True` (the Answer agent will then produce a not-found reply). Embedding API failures propagate after retries as `success=False`.

---

## NVIDIAAnswerAgent (`src/agents/answer_agent_nvidia.py`)

**Purpose:** generate the final user-facing answer with the NVIDIA cloud LLM (`mistralai/mistral-large-4-1t-a52b`) - no local model downloads.

**Constructor:** `NVIDIAAnswerAgent(name, model_name=..., api_key=None, base_url=..., temperature=0.5, max_tokens=4096, top_p=1.0, reasoning_effort="high", timeout=120.0)` - key/URL default to `NVIDIA_LLM_API_KEY` / `NVIDIA_BASE_URL`.

**Prompt:** a system message (answer ONLY from the provided context, respond in Persian/Farsi) plus a user message with the merged context and the question.

**Process:**

1. Read `final_context` from shared context (empty `Context` if absent).
2. `chat.completions.create(...)` with `reasoning_effort` forwarded - executed in a worker thread (`asyncio.to_thread`) with a hard `asyncio.wait_for` cap (`timeout + 30 s`), so the event loop is never blocked and requests cannot hang forever.
3. Empty generation -> fixed Persian apology message.
4. Any API failure -> `AgentResponse(success=False, error=...)`.

**Response metadata:** `source="nvidia_mistral"`, `model`, `response_length`, `mode="cloud_llm"`.

**Streaming (`stream`):** the full answer is generated first, then yielded in ~10-character chunks (a simplicity trade-off, not true token streaming).

> The previous LOCAL Gemma 2 agent (`src/agents/answer_agent_local.py`) is a DISABLED legacy layer kept for documentation - see [Development Guide](development.md) to re-enable it as a fallback layer.

## Mock Agents (`src/agents/mock_agents.py`)

Lightweight stubs used to test the orchestration flow without models or a vector store:

| Class | Behavior |
|-------|----------|
| `MockRetriever` | Sleeps 0.1 s, returns 3 fake docs (two relevant ~0.9 score, one irrelevant 0.12) |
| `MockPlanner` | Sleeps 0.05 s, returns 1 doc if the query contains "short", else 2 |
| `MockReasoner` | Sleeps 0.1 s, filters docs with `score > 0.5` |
| `MockAnswer` | Sleeps 0.2 s, returns a canned sentence listing the surviving doc texts |

---

## Adding a New Agent

1. Create `src/agents/my_agent.py` and subclass `BaseAgent`.
2. Implement `async def process(self, query, shared_context=None) -> AgentResponse`.
3. Read inputs from `shared_context`, write outputs under a **new, unambiguous key**.
4. Wrap everything in `try/except`; on failure return `AgentResponse(success=False, error=...)`.
5. Instantiate it in `main.py` and wire it into `GatewayOrchestrator` (add a parameter + a stage in `run()`).
6. For CPU-heavy work, wrap it in `await asyncio.to_thread(...)` like the Retriever/Reasoner do.