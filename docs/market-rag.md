# Market RAG (Supabase-backed)

The market RAG connects the Supabase `jobs` table to the retrieval + LLM stack: the database is the **source of truth**, and a derived local vector index powers bilingual market Q&A with citations.

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `SUPABASE_URL` | Supabase project URL (PostgREST base) |
| `SUPABASE_PUBLISHABLE_KEY` | Publishable key used for REST reads of `public.jobs` |
| `SUPABASE_DB_URL` | Direct Postgres connection string (kept for future SQL features, unused by the RAG today) |
| `MARKET_AUTO_SYNC` | `True` - auto-index new DB rows before each answer |
| `VECTOR_DB` | `qdrant` or `chroma` - where the job embeddings live (see configuration.md) |

> Reads require the `jobs` table to allow anonymous `select` (RLS policy). Writes never happen through this path.

## How It Works

1. **`build_index()`** fetches rows (newest first, paginated), embeds `title + description + skills + client_country` with the shared NVIDIA cloud embeddings, and indexes them in a dedicated persistent ChromaDB collection (`market_jobs` at `./data/chroma_market`).
2. A **manifest file** (`manifest.json`: job_id -> hash of the job text) makes rebuilds incremental - only new or changed jobs are re-embedded; unchanged ones are skipped.
3. **`ask_market(question, history, k)`** uses **hybrid retrieval**: (a) semantic search over the local index and (b) keyword search straight against Supabase (`title/description ilike`) with tokens extracted from the question - merged and deduplicated (default k = 8). The system prompt enforces **RULE 1: answer in the same language as the question** (English -> English, Arabic -> Arabic), requires `[job_id]` citations, and treats a mentioned profession/role as a job search (present the matching jobs instead of answering "not found"). Conversation history (last 6 turns) is supported.
4. **Auto-sync**: before each answer, the DB row count is compared with the indexed count (`Prefer: count=exact`); new/changed jobs are incrementally indexed so answers always see fresh data (`MARKET_AUTO_SYNC`).
4. Embedding is **one request per text** (the NVIDIA endpoint rejects multi-text batches with HTTP 422).

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/v1/market/status` | Indexed count, models, readiness |
| `POST` | `/v1/market/rebuild` | Fetch + (re)build the index. Body: `{"limit": 100, "reset": false}` |
| `POST` | `/v1/market/ask` | Ask a market question. Body: `{"question": "...", "history": [...], "k": 8, "temperature": 0.7, "max_tokens": 2048, "thinking": false}`
-> `{answer, sources, retrieved, model, temperature, thinking, latency_ms, usage}` |

Example:

```bash
curl -X POST http://localhost:8000/v1/market/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What skills are most requested in these jobs?", "temperature": 0.7}'
```

**Model controls (per request):** `temperature` (0-1.5), `max_tokens`, and `thinking`
(enable/disable reasoning for reasoning-capable models - safely ignored otherwise) can be
sent with any ask. The response always reports `model`, `latency_ms` and token `usage`.
The web console exposes these in the sidebar Model card and the bottom status bar
(tokens + latency + model).

## Notes and Limitations

- `relevance` in sources is derived from Chroma distance (`1 - distance`) and can be negative depending on the metric - treat it as a relative ranking, not a probability.
- The NVIDIA chat model can be slow under load; answers are capped with hard timeouts (90-120 s per LLM call, 180 s per request).
- Planned next steps (not implemented yet): `find_jobs(profile, k, filters)` for profile matching, `find_examples(job, k)` for proposal material, and market-analysis functions on top of the same index.