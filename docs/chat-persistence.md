# Chat (Persistent Conversations + Memory)

The **Chat** tab adds real conversations: multiple chats, message history saved in
Supabase, and an agent that remembers you across conversations.

## Storage (Supabase - auto-created at startup)

| Table | Purpose |
|-------|---------|
| `chat_sessions` | one row per conversation (`id, user_id, title, created_at, updated_at`) |
| `chat_messages` | full message history (`session_id, user_id, role, content, created_at`) |
| `user_memory` | long-term personal facts (`user_id, fact_key, fact_value`, unique per key) |

Tables are created automatically from `SUPABASE_DB_URL` (pg8000) when the server
boots. RLS is intentionally OFF for the local single-user setup - add policies
when auth arrives. Every row carries `user_id` (`CHAT_USER_ID`, default
`local-user`) so auth later plugs in without schema changes.

## Memory

- **Short-term**: the session's last 10 messages are injected into every reply's
  context - and they persist across server restarts (DB-backed).
- **Long-term**: after each exchange, a background LLM call extracts durable
  personal facts (name, profession, skills, location, languages, preferences)
  into `user_memory`. These facts are injected into every answer's system prompt,
  in every conversation. The chat endpoint sends them *stamped* with their
  last-updated date (`skills=... (from 2026-11-30)`) so the model can prefer
  fresh facts over stale ones.
- **CV facts (deterministic)**: attaching a CV also writes its profile
  (name, location, skills, languages, education, certifications, experience
  years) directly into `user_memory`, overwriting stale facts - attaching a CV
  is the user's explicit "save this about me" act. Free-text statements made
  afterwards still win, because the background extractor runs on every exchange.
  The extractor also receives the CV context note, so corrections like
  "no - the ones in my CV" resolve to the real values.
- **CV profile recall**: on turns without an attachment, the latest extracted
  CV profile is re-injected into the message context (compact bracketed note),
  so follow-up questions ("what are my certificates?") are answered from the
  stored extraction. Job-match questions ("best job based on my skills")
  additionally seed the market retrieval query with the user's skills.

## Attachments (uploads)

Chat messages may carry an uploaded file: the chat `+` menu lets you upload a
CV / resume or select one from the Uploads tab. The chosen file's id is sent as
`attachment_file_id`, the stored message gets an `attachment` (filename) column
value, and the model is informed of the file (name, size, storage path).
Storage details: [Uploads](uploads.md).

## Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/v1/chat/sessions` | list conversations (newest first) |
| `POST` | `/v1/chat/sessions` | create a conversation -> `{session_id}` |
| `GET` | `/v1/chat/sessions/{id}/messages` | full history |
| `DELETE` | `/v1/chat/sessions/{id}` | delete a conversation |
| `GET` | `/v1/chat/memory` | learned personal facts |
| `POST` | `/v1/chat/message` | send a message -> routed reply (normal/rag/database/tools) |

Chat messages go through the same smart layer as Ask (`/v1/ask`): the router
classifies the intent, and market questions are answered from the jobs database
with citations. Personal facts personalize every reply.

## Frontend

The Chat tab has a conversation list (+ New chat, delete), message bubbles, and a
Memory panel showing what the assistant has learned about you.
