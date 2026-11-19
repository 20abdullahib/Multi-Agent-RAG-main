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

**Constructor:** `PlannerAgent(name, openrouter_api_key=None, base_url=None, model_name="nvidia/nemotron-3-ultra-550b-a55b:free")`

**LLM mode** (when an API key is present):

- Uses LangChain `ChatOpenAI` against the OpenRouter base URL: `temperature=0.2`, `max_tokens=200`, `timeout=30`.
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

*Continued in the next section: ReasonerAgent, LocalAnswerAgent, mock agents, and how to add your own agent.*
---

## ReasonerAgent (`src/agents/reasoner_agent.py`)

**Purpose:** turn a raw retrieval list into a small, diverse, precisely-ranked context.

**Constructor:** `ReasonerAgent(name, embeddings=None, embedding_model_name="Qwen/Qwen3-Embedding-0.6B", cross_encoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", similarity_threshold=0.85)` - `embeddings` accepts a shared `HFInferenceEmbeddings` instance (cloud, HF Inference API)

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

## LocalAnswerAgent (`src/agents/answer_agent_local.py`)

**Purpose:** generate the final user-facing answer **locally** with Gemma 2 2B (no API cost, private, good Persian).

**Constructor:** `LocalAnswerAgent(name, model_name="google/gemma-2-2b-it", device="cpu", temperature=0.3, max_new_tokens=512, use_4bit_quantization=True)`

**Loading strategy:**

1. If `use_4bit_quantization` and device is CPU: try `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float32)`. `bitsandbytes` 4-bit mainly targets CUDA, so on CPU-only machines this usually fails.
2. On failure (or when disabled): load a plain `text-generation` pipeline (`device=-1` for CPU).
3. If everything fails, `self.pipeline = None` - the agent switches to **fallback responses** at runtime instead of crashing.

**Prompt template** (`_build_prompt`, Gemma chat format):

```
<start_of_turn>user
Context:
{context_text or "No context available."}

User Question: {query_text}

Answer the question based ONLY on the context above. If the answer is not in
the context, say "I couldn't find this information in the provided documents."
Keep your response in Persian/Farsi.
<end_of_turn>
<start_of_turn>model
```

**Process:**

1. Read `final_context` from shared context (empty `Context` if absent).
2. If the pipeline is `None`: return `_fallback_response` - either the first document excerpt (truncated to 500 chars) with a warning header, or a not-found message; metadata `mode="fallback"`.
3. Otherwise generate with `do_sample=True` and `pad_token_id=eos_token_id`, strip the prompt from the output.
4. Empty generation -> fixed Persian apology message.

**Response metadata:** `source="gemma_2"`, `model`, `response_length`, `mode="local_llm"`.

**Streaming (`stream`):** the full answer is generated first, then yielded in **10-character chunks** (a simplicity trade-off, not true token streaming). Errors are yielded as a warning chunk.

> Note: the `pipeline(...)` call is synchronous inside the async `process`, so generation blocks the event loop for its duration (see [Development Guide](development.md), known issue 11).

---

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