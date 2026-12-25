# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    ANONYMIZED_TELEMETRY=False

WORKDIR /srv

# CPU-only PyTorch: the default wheel pulls several GB of CUDA libraries we never use.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- tests and evals -------------------------------------------------------
FROM base AS dev
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
CMD ["python", "-m", "pytest"]

# ---- the API service -------------------------------------------------------
FROM base AS runtime
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /srv/chroma_db /srv/storage /models \
    && chown -R app:app /srv /models
COPY --chown=app:app app ./app
COPY --chown=app:app data ./data
USER app
# Bake both models into the image: start-up needs no network and takes seconds.
ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('${EMBEDDING_MODEL}', device='cpu'); CrossEncoder('${RERANKER_MODEL}', device='cpu')"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
