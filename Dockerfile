# syntax=docker/dockerfile:1

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system

WORKDIR /app

# Runtime libs: libgomp1 (XGBoost), libpq5 (PostgreSQL client), curl (healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install locked dependencies using a BuildKit cache mount (keeps wheels out of final image)
ARG EXTRA_ARGS=""
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project ${EXTRA_ARGS}

# Copy project source and configuration
COPY configs ./configs
COPY src ./src
COPY dvc.yaml dvc.lock ./

# Create non-root user and chown ONLY writable runtime directories (avoids .venv copy-up)
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/raw /app/data/processed /app/artifacts /app/mlruns /app/mlartifacts /app/reports \
    && chown -R appuser:appuser /app/data /app/artifacts /app/mlruns /app/mlartifacts /app/reports

USER appuser

# 8000: FastAPI CTR serving router | 8501: Shadow Observatory UI
EXPOSE 8000 8501

# Note: override healthcheck in docker-compose.yml when running the UI on port 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]