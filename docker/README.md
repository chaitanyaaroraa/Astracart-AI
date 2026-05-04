# Docker

Production-ready container for AstraCart AI — runs FastAPI (port 8010) and
Gradio (port 7870) in a single container.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Image definition — Python 3.12-slim base, tini PID 1, non-root user, healthcheck |
| `docker-compose.yml` | One-command bring-up; persists SQLite + cache on a named volume |

## Important: build from the project root

The build context is the **repo root**, not this `docker/` folder, because:
- `Dockerfile` does `COPY backend ./backend` etc. from the build context
- Docker reads `.dockerignore` from the build-context root (the repo root)

So always run Docker commands from the repo root:

```bash
# Build
docker build -t astracart-ai -f docker/Dockerfile .

# Run standalone
docker run --rm -p 8010:8010 -p 7870:7870 \
    -e GEMINI_API_KEY=your-key \
    -v astracart-data:/app/data astracart-ai

# Or via compose (recommended)
docker compose -f docker/docker-compose.yml up --build
docker compose -f docker/docker-compose.yml down
docker compose -f docker/docker-compose.yml logs -f
```

After startup, open <http://127.0.0.1:7870>.

## Why `.dockerignore` lives at the project root

Docker reads `.dockerignore` from the **build-context root** (the path you
pass to `docker build`). Since we always build from the repo root, the
`.dockerignore` must live there too — moving it into `docker/` would be
silently ignored.
