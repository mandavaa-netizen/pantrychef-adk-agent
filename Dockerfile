# syntax=docker/dockerfile:1.7
# Multi-stage, non-root production container for PantryChef ADK Agent

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY pantrychef_agent ./pantrychef_agent

RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-cache .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    PANTRYCHEF_HOST="0.0.0.0" \
    PANTRYCHEF_PORT="8080" \
    PANTRYCHEF_A2A_PORT="8081" \
    PANTRYCHEF_OTEL_EXPORTER="jsonl" \
    PANTRYCHEF_TRACE_FILE="/app/.pantrychef_data/traces.jsonl" \
    PANTRYCHEF_MEMORY_FILE="/app/.pantrychef_data/memory_store.json" \
    PANTRYCHEF_SESSION_DB_URL="sqlite+aiosqlite:////app/.pantrychef_data/sessions.db"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup pantrychef_agent ./pantrychef_agent
COPY --chown=appuser:appgroup eval ./eval
COPY --chown=appuser:appgroup pyproject.toml README.md LICENSE ./

RUN mkdir -p /app/.pantrychef_data && chown -R appuser:appgroup /app/.pantrychef_data

USER appuser

EXPOSE 8080 8081

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)" || exit 1

CMD ["uvicorn", "pantrychef_agent.api_server:api_app", "--host", "0.0.0.0", "--port", "8080"]
