# LogPulse - API + dashboard + CLI. Data and outputs are mounted, not baked in.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    LOGPULSE_DATA_DIR=/app/data LOGPULSE_OUTPUT_DIR=/app/outputs LLM_CACHE_DIR=/app/.cache/llm
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[llm,graph]"

COPY scripts ./scripts
COPY data/samples ./data/samples

RUN useradd --create-home --uid 1000 logpulse && mkdir -p /app/outputs /app/.cache && chown -R logpulse /app
USER logpulse

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["logpulse", "serve", "--host", "0.0.0.0", "--port", "8000"]
