# Market RAG (Supabase-backed)

The market RAG connects the Supabase `jobs` table to the retrieval + LLM stack: the database is the **source of truth**, and a derived local vector index powers bilingual market Q&A with citations.

## Environment Variables

| Variable | Purpose |
|----------|---------|
| `SUPABASE_URL` | Supabase project URL (PostgREST base) |
| `SUPABASE_PUBLISHABLE_KEY` | Publishable key used for REST reads of `public.jobs` |
| `SUPABASE_DB_URL` | Direct Postgres connection string (kept for future SQL features, unused by the RAG today) |

> Reads require the `jobs` table to allow anonymous `select` (RLS policy). Writes never happen through this path.

## How It Works

1. **`build_index()`** fetches rows (newest first, paginated), embeds `title + description + skills + client_country` with the shared NVIDIA cloud embeddings, and indexes them in a dedicated persistent ChromaDB collection (`market_jobs` at `./data/chroma_market`).
2. A **manifest file** (`manifest.json`: job_id -> hash of the job text) makes rebuilds incremental - only new or changed jobs are re-embedded; unchanged ones are skipped.
3. **`ask_market(question, history, k)`** embeds the question, retrieves the top-k job posts, and answers with the NVIDIA chat model. The system prompt requires `[job_id]` citations, forbids inventing jobs/budgets/skills, and answers in the question's language (Arabic or English). Conversation history (last 6 turns) is supported.
4. Embedding is **one request per text** (the NVIDIA endpoint rejects multi-text batches with HTTP 422).

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/v1/market/status` | Indexed count, models, readiness |
| `POST` | `/v1/market/rebuild` | Fetch + (re)build the index. Body: `{"limit": 100, "reset": false}` |
| `POST` | `/v1/market/ask` | Ask a market question. Body: `{"question": "...", "history": [...], "k": 5}` -> `{answer, sources, retrieved}` |

Example:

```bash
curl -X POST http://localhost:8000/v1/market/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What skills are most requested in these jobs?"}'
```

## Notes and Limitations

- `relevance` in sources is derived from Chroma distance (`1 - distance`) and can be negative depending on the metric - treat it as a relative ranking, not a probability.
- The NVIDIA chat model can be slow under load; answers are capped with hard timeouts (90-120 s per LLM call, 180 s per request).
- Planned next steps (not implemented yet): `find_jobs(profile, k, filters)` for profile matching, `find_examples(job, k)` for proposal material, and market-analysis functions on top of the same index.