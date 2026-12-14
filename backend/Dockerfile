FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    HF_HOME=/data/fastembed_cache/hf_home \
    XDG_CACHE_HOME=/data/fastembed_cache/xdg_cache

WORKDIR /app

# Install uv for fast deterministic dependency installation
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

COPY pyproject.toml ./
RUN uv pip install --no-cache -r pyproject.toml

COPY app ./app

RUN addgroup --system appgroup && adduser --system --home /home/appuser --ingroup appgroup appuser \
    && mkdir -p /home/appuser /data/uploads /data/fastembed_cache/hf_home /data/fastembed_cache/xdg_cache \
    && chown -R appuser:appgroup /app /home/appuser /data/uploads /data/fastembed_cache

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
