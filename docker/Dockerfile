# syntax=docker/dockerfile:1.7
#
# AstraCart AI — single-container image running the FastAPI backend
# (port 8010) and the Gradio frontend (port 7870) in one process via
# `python run.py all`. Production-ready: pinned base image, tini for proper
# signal handling, non-root user, healthcheck, layered for cache reuse.
#
# Build (run from PROJECT ROOT, not from this folder):
#   docker build -t astracart-ai -f docker/Dockerfile .
#
# Or via compose:
#   docker compose -f docker/docker-compose.yml up --build
#
# Run standalone:
#   docker run --rm -p 8010:8010 -p 7870:7870 \
#       -e GEMINI_API_KEY=your-key \
#       -v astracart-data:/app/data astracart-ai
#

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# tini = correct signal forwarding to the Python process so `docker stop`
# triggers graceful shutdown of FastAPI/Gradio. curl is used by HEALTHCHECK.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tini curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Dependencies layer — copied first so re-builds skip pip when only
#    application code changes.
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# 2. Application source.
COPY backend ./backend
COPY data ./data
COPY frontend.py run.py ./

# 3. Non-root user (UID 10001 fits common cluster security policies).
RUN groupadd --system --gid 10001 app \
 && useradd  --system --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app \
 && chown -R app:app /app
USER app

# 4. Container-friendly defaults: bind to 0.0.0.0 so ports are reachable
#    from outside the container, frontend talks to backend over loopback.
ENV BACKEND_HOST=0.0.0.0 \
    FRONTEND_HOST=0.0.0.0 \
    BACKEND_PORT=8010 \
    FRONTEND_PORT=7870 \
    BACKEND_URL=http://127.0.0.1:8010 \
    GEMINI_MODEL=gemini-2.5-flash-lite \
    DB_PATH=/app/data/ecommerce.db \
    CSV_PATH=/app/data/products.csv

# 5. Persist runtime state (SQLite DB + answer cache) on a volume so it
#    survives `docker run --rm`. The CSV is baked into the image.
VOLUME ["/app/data"]

# 6. FastAPI on 8010, Gradio on 7870.
EXPOSE 8010 7870

# 7. The backend's `/` endpoint returns service info — perfect liveness probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8010/ >/dev/null || exit 1

# 8. tini as PID 1 → forwards SIGTERM/SIGINT cleanly to the Python process.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "run.py", "all"]
