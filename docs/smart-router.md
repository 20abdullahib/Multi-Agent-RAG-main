# Smart Router (Thinking Layer)

**Freelancer Assistant App** is a multi-agent system that connects the LLM to the
jobs database: answers come only from the database rows or registered tools.
The unified entry point `POST /v1/ask` puts a **thinking layer** in front of every
user prompt: the **Router Agent** thinks about the message, optimizes it, and
decides the correct action.

The web console is served at `/{APP_NAME}` (default `/freelancer-assisatant-app`);
`/` and dash-less/underscore variants redirect there. `DEBUG_MODE=true` switches
Python + uvicorn logging to verbose DEBUG.

## Flow

```text
user prompt -> RouterAgent (LLM, JSON contract)
                 |-- intent + optimized_prompt + filters + reasoning
                 v
   SmartAsk dispatch:
     normal   -> direct LLM answer (no retrieval)
     rag      -> MarketRAG hybrid search (semantic + Supabase keyword) + cited answer
     database -> SupabaseJobsClient.query_jobs(filters) + cited answer
     tools    -> registered tool dispatch (fallback: rag)
```

## Router output contract

```json
{
  "intent": "normal | rag | database | tools",
  "tool": null,
  "optimized_prompt": "clean, self-contained query in the user's language",
  "filters": {"source": null, "language": null, "budget_min": null,
               "budget_max": null, "posted_after": null, "keywords": []},
  "reasoning": "one short sentence"
}
```

If the LLM is unavailable or returns unparsable output, `RouterAgent._rule_based`
routes deterministically (greetings -> normal, count/filter words -> database,
everything else -> rag) so the app never breaks.

## Response envelope

`{answer, sources, retrieved, intent, tool, optimized_prompt, routing_reasoning,
routed_by, router_latency_ms, model, latency_ms, usage}` - `usage` merges the
router call and the answer call.

## Endpoint

`POST /v1/ask` - body: `{question, history?, k?, temperature?, max_tokens?, thinking?}`
(same fields as `/v1/market/ask`). Set `ROUTER_ENABLED=false` to disable; the
endpoint then returns 503 and `/v1/market/ask` keeps working.

## Adding tools (later)

Tools live in a registry in `src/agents/router_agent.py`:

```python
from src.agents.router_agent import register_tool

register_tool(
    "price_scraper",
    "Fetches current freelance rates for a profession",
    lambda prompt, filters: {"answer": "...", "sources": []},
)
```

Each tool receives `(optimized_prompt, filters)` and returns a string or a dict
with at least `{"answer": ...}` (+ optional `sources`). Registered tools are
listed in the router prompt automatically; when the router picks `tools` for an
unregistered tool, SmartAsk falls back to the RAG path.

## Frontend

The web console "Ask" tab shows the thinking layer transparently under
"Routing (thinking layer)": intent, routed_by, router latency, reasoning and the
optimized prompt. The Embedding tab is hidden (its code remains, just not
linked); the Jobs Index sync/rebuild controls live in the System tab.
