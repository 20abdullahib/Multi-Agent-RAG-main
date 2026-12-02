# Tools System

Each tool lives in `src/tools/<name>/` and is registered with the Router
Agent at startup. Tool documentation is stored in the Supabase
`tools_registry` table and served over REST so the LLM router can read it.

## Layout

```
src/tools/
|-- __init__.py        # register_builtin_tools() - called from main.py
|-- registry.py        # DEFAULT_TOOLS docs, DDL, ToolRegistry (pg8000)
|-- api.py             # GET /v1/tools, GET /v1/tools/{name}
|-- ocr/
|   -- nvidia_ocr.py  # NvidiaOCR - NVIDIA vision model for scans/images
-- ats/
    |-- router.py      # /v1/tools/ats/extract, /profile, /score
    |-- store.py       # ExtractionStore (file_extractions table)
    |-- resume_parser.py  # PDF (fitz->OCR fallback), DOCX, TXT, images
    |-- ats_scorer.py  # JD parsing + rule-based scoring
    -- ats_tool.py    # run_ats_tool + auto_extract_for_attachment
```

## Tool contract

A tool registers a callable with signature:

```python
def my_tool(prompt: str, filters: dict, attachment: dict | None) -> {"answer": str}
```

- `prompt` - the router-optimized user message.
- `filters` - optional dict extracted by the Router Agent.
- `attachment` - uploaded file record (`id`, `filename`, `storage_path`,
  `mime_type`, `kind`, `user_id`) or `None`.
- Return value must be a dict with an `"answer"` string (a plain string is
  also accepted by `SmartAsk._answer_tools`).

Registration happens in `register_builtin_tools()`:

1. `ToolRegistry().ensure_table()` - creates `tools_registry` if missing.
2. `seed_defaults()` - upserts DEFAULT_TOOLS docs (`on_conflict=name`).
3. `registry.list_tools()` -> `set_tools_prompt(text)` on the Router Agent
   (injects the docs into the routing system prompt).
4. `register_tool(name, description, fn)` per built-in tool.

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/tools` | list all tools with full docs |
| GET | `/v1/tools/{name}` | one tool's doc |
| POST | `/v1/tools/ats/extract/{file_id}` | extract a stored upload now |
| GET | `/v1/tools/ats/profile/{file_id}` | fetch stored extraction |
| POST | `/v1/tools/ats/score` | score resume vs job description |

## ATS tool

Two modes, chosen automatically from the prompt:

- **Extract** - parses the attached resume into a structured profile
  (name, contact, skills, languages, education, certifications
  `[name, issuer, date, url]`, experience, links, total years).
  Stored in `file_extractions` **and** written to long-term memory
  (`user_memory`): the CV acts as the user's latest declaration, so its
  facts overwrite stale ones. Rows extracted before the certifications
  schema are re-extracted automatically on the next attach/score call
  (a cached row without a `certifications` key is treated as stale).
- **Score** - parses the job description in the prompt (or `job_description`
  field), then rule-scores the stored resume:
  - must-have skills 70% weight (70% coverage = full points)
  - nice-to-have skills 20% weight
  - experience 10% weight (meets required years = full points)
  - hard knockouts (missing must-have, under experienced) -> Reject
  - Decision: score ≥ `ATS_SHORTLIST_THRESHOLD` -> Shortlist,
    ≥ `ATS_REVIEW_THRESHOLD` -> Review, else Reject.

Parsing order for PDFs: embedded text layer (PyMuPDF/fitz) -> NVIDIA OCR
when the text layer is shorter than `OCR_MIN_TEXT_CHARS` (scans/images),
capped at `OCR_MAX_PAGES`. DOCX via python-docx, TXT read directly.
Answers are bilingual (English/Arabic) following the prompt language.

## Chat integration

When a message carries `attachment_file_id`, `routes.py` fetches the upload
record and calls `auto_extract_for_attachment()` (best-effort, never fails
the chat):

- resume -> `[The user's CV "<filename>": name ...; skills ...; education ...; certifications ...]` context note
- other docs -> `[Attached file processed - summary: ...]`
- extraction failure -> empty note, chat proceeds normally

The same profile note is **re-injected on every follow-up turn without an
attachment** (`_latest_profile_note()` in `routes.py`, reading the latest
`file_extractions` row), so the assistant keeps answering from the CV data
after the attach turn.

The full attachment record is also passed through `SmartAsk.ask(...,
attachment=...)` so the routed tool receives it directly.

## Environment variables

All `OCR_*` / `ATS_*` variables are listed in `docs/configuration.md`;
the complete tool documentation lives in the `tools_registry` table
(see `DEFAULT_TOOLS` in `src/tools/registry.py`).

## Adding a new tool

1. Create `src/tools/<name>/` with the implementation + a `run_<name>_tool`
   entry point honoring the contract above.
2. Add a DEFAULT_TOOLS entry in `src/tools/registry.py` matching the
   `tools_registry` columns: `name`, `title`, `folder`, `description`,
   `use_when`, `instructions`, `parameters` (list of
   `{name, type, required, description}`), `enabled`.
3. Register it in `register_builtin_tools()` and mount its router in
   `main.py` if it exposes REST endpoints.
4. Restart - the registry table is re-seeded automatically.
