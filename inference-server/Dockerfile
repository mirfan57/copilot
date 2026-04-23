# IRIS Inference Server – serves embedding & reranking models via HTTP
FROM python:3.11-slim-bullseye

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# System dependencies for torch / FlagEmbedding build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    zlib1g-dev \
    curl \
    libssl-dev \
    openssl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install uv package manager (much faster than pip)
RUN pip install --no-cache-dir uv

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements.txt

# Pre-download models at build time so runtime does not need outbound access to Hugging Face
ENV HF_HOME=/app/models
ENV TRANSFORMERS_CACHE=/app/models
RUN mkdir -p /app/models && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('Snowflake/snowflake-arctic-embed-s')" && \
    python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L12-v2')"

COPY ./app /app/app

EXPOSE 6847

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "6847", "--timeout-keep-alive", "1800"]
