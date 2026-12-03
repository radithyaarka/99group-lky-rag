# Dockerfile for a Hugging Face Space (sdk: docker).

FROM python:3.12-slim

WORKDIR /app

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[dev]" \
    && pip uninstall -y pytest httpx

# The corpus is generated offline and committed, so the image needs no network
# and rebuilds instantly.
COPY corpus ./corpus
COPY eval ./eval
COPY scripts ./scripts
COPY static ./static
COPY templates ./templates

# The app reads these from the environment: spaces get secrets, never a .env file.
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PORT=7860

RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/health', timeout=4)"

CMD ["python", "-m", "uvicorn", "lkyrag.api:app", "--host", "0.0.0.0", "--port", "7860"]
