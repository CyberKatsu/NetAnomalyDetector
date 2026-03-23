# ─────────────────────────────────────────────────────────────────────
# NetAnomalyDetector — Dockerfile
# Multi-stage: builder installs deps, runtime copies only what's needed.
# ─────────────────────────────────────────────────────────────────────

FROM python:3.11-slim AS builder

WORKDIR /app

# System deps for building wheels (numpy, tensorflow).
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[dev]"

# ── Runtime image ─────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder.
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source.
COPY . .

# Expose API port.
EXPOSE 8000

# Default command: run the FastAPI server.
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
