# Uploads (CV / resume)

Files (CV / resume) can be uploaded from two places in the web console and are
stored in **Supabase Storage**, with their paths registered in a database
table so the assistant can resolve them later.

- **Chat composer:** the `+` button next to the input opens a menu with
  *Upload file…* and *Select resume* (from already-uploaded files).
  A selected resume shows as a chip above the input (like ChatGPT attachments)
  and is attached to the next message; the selection clears after sending.
- **Uploads tab:** a big dashed `+` card uploads a file; below it, the list of
  uploaded files (open / use as resume / delete).

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `UPLOAD_MAX_SIZE_MB` | `15` | Maximum accepted file size in megabytes |
| `UPLOAD_ALLOWED_EXTENSIONS` | `pdf,docx,doc` | Accepted file types (PDF and DOC/DOCX only) |
| `UPLOAD_BUCKET` | `uploads` | Supabase Storage bucket name (auto-created) |

## Storage layout

- **Bucket:** `uploads` (public read) - created automatically at startup if
  missing. Because only the publishable key is configured, bucket creation and
  its RLS policies run through the direct Postgres connection
  (`SUPABASE_DB_URL` via pg8000): a row in `storage.buckets` plus two policies
  on `storage.objects` (`allow anon upload to uploads`, `allow anon read uploads`).
  If the bucket disappears, the first upload recreates it and retries.
- **Object key:** `{user_id}/{timestamp}_{uuid8}_{safe_filename}`
- **Metadata table:** `uploaded_files`
  (`id, user_id, filename, storage_path UNIQUE, mime_type, size_bytes, kind, created_at`),
  auto-created at startup like the chat tables.

> ⚠️ The bucket is **public-read** for simplicity (local single-user setup).
> CVs are personal data - for a multi-user deployment switch the bucket to
> private and serve downloads through signed URLs instead.

## API (all under `/v1/uploads`, see `src/uploads/router.py`)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/uploads` | Multipart upload (`file`, optional `kind`, default `resume`). Validates extension + size from `.env`. Returns the metadata row + `public_url`. |
| `GET` | `/v1/uploads` | List the user's files (newest first, with `public_url`). |
| `GET` | `/v1/uploads/{id}/download` | Proxy-download one file. |
| `DELETE` | `/v1/uploads/{id}` | Delete the storage object and the metadata row. |

## How the assistant gets files later

Every uploaded file's path is saved in `uploaded_files.storage_path`. When a
chat message is sent with `attachment_file_id` (the resume picked from the
`+` menu), `POST /v1/chat/message` resolves the row and prepends a note to the
model context, e.g.:

```
[The user attached their resume file: omar_cv.pdf (application/pdf, 214 KB,
storage path: local-user/20261128..._omar_cv.pdf)]
```

The friendly filename is also stored on the `chat_messages.attachment` column
(added idempotently) and rendered as a 📎 line in the conversation.

## Code map (all new files)

| File | Role |
|---|---|
| `src/uploads/storage.py` | Bucket ensure (SQL) + upload/delete/download via Storage REST |
| `src/uploads/store.py` | `uploaded_files` table (DDL + PostgREST CRUD) |
| `src/uploads/router.py` | FastAPI endpoints `/v1/uploads*` (validation from env) |
| `frontend/uploads.js` | Upload UI shared by the chat `+` menu and the Uploads tab. Self-contained: defines local `upEl`/`upEsc` helpers and is loaded **after** `app.js` (which owns the global `$`), so load order can never break the wiring |

## Limitations (by design, for now)

- Files are stored, registered, selectable and downloadable - but **not parsed**:
  the assistant only learns the filename/path. PDF/DOCX text extraction
  (so the AI can actually read the CV) is the natural next step.
- Uploads are validated by extension + size, not by content sniffing.