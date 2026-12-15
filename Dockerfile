# syntax=docker/dockerfile:1

FROM python:3.11-slim

LABEL org.opencontainers.image.title="Universal Multi-Provider AI Image Router Worker (512MB RAM Optimized)" \
      org.opencontainers.image.description="Lightweight async FastAPI + httpx image router supporting Cloudflare Workers AI (FLUX), Hugging Face Router, Pollinations, and OpenAI-compatible APIs with key rotation and automatic fallback"

# Low-RAM & Runtime Defaults (all overridable via Render / Railway / Fly / Docker env vars)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000 \
    MAX_CONCURRENT_JOBS=2 \
    REQUEST_TIMEOUT_SECONDS=75 \
    COOLDOWN_SECONDS=60 \
    CF_MODEL=@cf/black-forest-labs/flux-1-schnell \
    CF_STEPS=4 \
    CF_SEND_DIMENSIONS=false \
    POLLINATIONS_MODEL=flux \
    ALLOW_KEYLESS_POLLINATIONS=true \
    # Keep false on Render Free Tier so worker sleeps when idle (n8n wakes it up via /health)
    ENABLE_SELF_PING=false \
    SELF_PING_INTERVAL=600

# Minimal system deps: ca-certificates (HTTPS), wget (healthcheck/self-ping), tini (PID 1 reaper)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ca-certificates \
      wget \
      tini && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Universal Boot Wrapper (dynamic PORT + optional self-ping + graceful tini shutdown)
COPY --chmod=755 <<'EOF' /usr/local/bin/universal-entrypoint.sh
#!/bin/sh
set -eu

TARGET_PORT="${PORT:-10000}"

if [ "${ENABLE_SELF_PING:-false}" = "true" ]; then
  PUBLIC_URL="${PUBLIC_BASE_URL:-}"
  if [ -z "$PUBLIC_URL" ]; then
    if [ -n "${RENDER_EXTERNAL_URL:-}" ]; then
      PUBLIC_URL="${RENDER_EXTERNAL_URL%/}"
    elif [ -n "${RAILWAY_PUBLIC_DOMAIN:-}" ]; then
      PUBLIC_URL="https://${RAILWAY_PUBLIC_DOMAIN%/}"
    elif [ -n "${KOYEB_PUBLIC_DOMAIN:-}" ]; then
      PUBLIC_URL="https://${KOYEB_PUBLIC_DOMAIN%/}"
    elif [ -n "${FLY_APP_NAME:-}" ]; then
      PUBLIC_URL="https://${FLY_APP_NAME}.fly.dev"
    fi
  fi

  case "$PUBLIC_URL" in
    https://*)
      INTERVAL="${SELF_PING_INTERVAL:-600}"
      case "$INTERVAL" in
        ""|*[!0-9]*) INTERVAL=600 ;;
      esac
      if [ "$INTERVAL" -lt 60 ]; then INTERVAL=60; fi
      PING_URL="${PUBLIC_URL%/}/health"

      (
        set +e
        while true; do
          sleep "$INTERVAL"
          wget -qO /dev/null -T 10 "$PING_URL" 2>/dev/null || true
        done
      ) &
      ;;
  esac
fi

if [ "$$" -eq 1 ] && command -v tini >/dev/null 2>&1; then
  exec tini -- uvicorn main:app --host 0.0.0.0 --port "$TARGET_PORT" --workers 1 --timeout-keep-alive 30
else
  exec uvicorn main:app --host 0.0.0.0 --port "$TARGET_PORT" --workers 1 --timeout-keep-alive 30
fi
EOF

COPY . .
RUN useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 10000

HEALTHCHECK --interval=60s --timeout=10s --start-period=20s --retries=3 \
  CMD sh -c 'wget -qO- "http://127.0.0.1:${PORT:-10000}/health" >/dev/null || exit 1'

ENTRYPOINT ["/usr/local/bin/universal-entrypoint.sh"]
