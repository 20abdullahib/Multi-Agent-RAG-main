# Deployment

What is containerized today, how to deploy in the current shape, and how to productionize.

---

## Current State

| Artifact | Status |
|----------|--------|
| `docker-compose.yml` | Runs **Redis only**: `redis:7-alpine`, container `multiagent_redis`, port `6379`, named volume `redis_data`, `restart: unless-stopped` |
| `Dockerfile` | **Empty (0 bytes)** - the application itself is not containerized yet |

The intended architecture is therefore: stateless FastAPI app running natively (it needs model weights and a ChromaDB directory), with Redis as the only containerized dependency.

## Option A - Native App + Docker Redis (recommended today)

```bash
docker compose up -d                 # Redis on localhost:6379

# ensure .env has REDIS_URL=redis://localhost:6379/0  (watch the 6379/6381 mismatch)
python scripts/ingest_data.py        # build ./data/chroma_db once
python main.py                       # app on :8000
```

State lives on the host: `./data/chroma_db` (vectors), HuggingFace cache (`~/.cache/huggingface`), and the in-process conversation memory.

## Option B - Build an Application Image

The `Dockerfile` is empty; here is a working starting point you can paste into it:

```dockerfile
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf-cache

WORKDIR /app

# requirements.txt is UTF-16; normalize to UTF-8 for maximum tooling compatibility
RUN pip install --upgrade pip
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY main.py ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

And extend `docker-compose.yml`:

```yaml
services:
  app:
    build: .
    container_name: multiagent_app
    ports:
      - "8000:8000"
    env_file: .env
    environment:
      REDIS_URL: redis://redis:6379/0
    volumes:
      - ./data:/app/data              # persistent ChromaDB
      - hf_cache:/app/hf-cache        # model weights persist across rebuilds
    depends_on:
      - redis

  redis:
    image: redis:7-alpine
    container_name: multiagent_redis
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    restart: unless-stopped

volumes:
  redis_data:
  hf_cache:
```

Notes:

- Convert `requirements.txt` to UTF-8 first (`Get-Content requirements.txt | Set-Content -Encoding UTF8 requirements.txt`) - some Docker base images/pip paths dislike UTF-16.
- Model downloads happen on first start unless the `hf_cache` volume is pre-populated; the Gemma 2 download additionally requires accepting the license and providing `HF_TOKEN`.
- The image is large (PyTorch + models); consider CPU-only torch wheels or a GPU base image for `DEVICE=cuda`.
- `HF_HOME` in the Dockerfile routes the HuggingFace cache into the mounted volume.

## Production Checklist

- [ ] **Authentication** - none today; add an API-key/OAuth dependency before exposure.
- [ ] **TLS** - terminate at a reverse proxy (nginx/Traefik/Caddy) in front of Uvicorn.
- [ ] **CORS + rate limiting** - the pipeline is CPU-heavy; protect `/v1/chat*`.
- [ ] **Redis hardening** - set a password (`--requirepass`), enable AOF/RDB persistence, keep the volume.
- [ ] **Secrets** - inject `OPENROUTER_API_KEY` / `NVIDIA_API_KEY` via the orchestrator's secret manager, never bake them into images.
- [ ] **Statefulness** - conversation memory is in-process; run a single worker or externalize memory to Redis (see `src/memory/long_term.py`).
- [ ] **Health checks** - wire `/health` into container/orchestrator healthchecks.
- [ ] **Observability** - ship structured logs; consider adding request IDs and latency metrics per agent stage.
- [ ] **GPU** - for `DEVICE=cuda`, use an NVIDIA base image, verify 4-bit quantization works (it is CPU-ineffective today).
- [ ] **Backups** - `data/chroma_db` is rebuildable via `scripts/ingest_data.py` only if your source documents live elsewhere; keep the real corpus under version control or a document store.

## Scaling Notes

- **Vertical first:** the bottleneck is local LLM generation; a GPU gives the biggest win.
- **Horizontal:** the app is stateless except for conversation memory; with the Redis-memory migration several app replicas can share one Redis and one ChromaDB (or move to a managed vector DB).
- **Cache:** Redis-backed caching already works across replicas.