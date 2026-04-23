"""
IRIS Inference Server - Serves embedding and reranking models via HTTP API

This service loads and serves:
- SentenceTransformer embedding model for text embedding generation
- Cross-encoder reranking model for search result reranking

Separates heavy ML model loading from the main IRIS Co-Pilot application,
enabling faster startup and independent scaling of ML inference.
"""

import os
import gc
import time
import asyncio
import logging
from typing import List
from contextlib import asynccontextmanager

import torch
import coloredlogs
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, CrossEncoder

# Setup logging
coloredlogs.install(level='INFO', isatty=True)
logger = logging.getLogger("inference_server")

# ---------------------------------------------------------------------------
# Configuration from environment variables
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "Snowflake/snowflake-arctic-embed-s")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))
RERANKING_MODEL_NAME = os.getenv("RERANKING_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L12-v2")
ENABLE_RERANKING = os.getenv("ENABLE_RERANKING", "true").lower() == "true"
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "6847"))

# ---------------------------------------------------------------------------
# Global model references (populated during startup lifespan)
# ---------------------------------------------------------------------------
_embedding_model: SentenceTransformer = None
_reranker_model: CrossEncoder = None
_device = "cuda" if torch.cuda.is_available() else "cpu"
_embedding_memory_bytes = 0
_reranker_memory_bytes = 0


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class EmbeddingRequest(BaseModel):
    texts: List[str] = Field(..., description="List of texts to generate embeddings for")
    normalize: bool = Field(default=True, description="Whether to L2-normalize embeddings")
    batch_size: int = Field(default=32, description="Batch size for encoding")


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    dimension: int
    count: int


class RerankRequest(BaseModel):
    query: str = Field(..., description="Search query")
    documents: List[str] = Field(..., description="List of document texts to score against query")


class RerankResponse(BaseModel):
    scores: List[float]
    count: int


# ---------------------------------------------------------------------------
# Application lifespan – loads models at startup, cleans up at shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embedding_model, _reranker_model, _embedding_memory_bytes, _reranker_memory_bytes

    logger.info("=" * 60)
    logger.info("Starting IRIS Inference Server")
    logger.info(f"  Device           : {_device}")
    logger.info(f"  Embedding model  : {EMBEDDING_MODEL_NAME}")
    logger.info(f"  Reranking model  : {RERANKING_MODEL_NAME} (enabled={ENABLE_RERANKING})")
    logger.info("=" * 60)

    # ---- Load embedding model ----
    try:
        start = time.time()
        logger.info(f"🔵 Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        load_time = time.time() - start

        try:
            param_count = sum(p.numel() for p in _embedding_model[0].auto_model.parameters())
            _embedding_memory_bytes = param_count * 4  # float32
        except Exception:
            _embedding_memory_bytes = 0

        max_seq = getattr(_embedding_model, 'max_seq_length', 'Unknown')
        logger.info(
            f"✅ Embedding model loaded in {load_time:.2f}s "
            f"(max_seq_length={max_seq}, dim={EMBEDDING_DIMENSION}, memory~{_embedding_memory_bytes:,} bytes)"
        )
    except Exception as e:
        logger.error(f"❌ Failed to load embedding model: {e}")
        raise

    # ---- Load reranking model ----
    if ENABLE_RERANKING:
        try:
            start = time.time()
            logger.info(f"🔵 Loading reranking model: {RERANKING_MODEL_NAME}")
            _reranker_model = CrossEncoder(
                RERANKING_MODEL_NAME,
                device=_device,
            )
            load_time = time.time() - start

            try:
                if hasattr(_reranker_model, 'model'):
                    param_count = sum(p.numel() for p in _reranker_model.model.parameters())
                    _reranker_memory_bytes = param_count * 2  # fp16
            except Exception:
                _reranker_memory_bytes = 0

            logger.info(f"✅ Reranking model loaded in {load_time:.2f}s (memory~{_reranker_memory_bytes:,} bytes)")
        except Exception as e:
            logger.error(f"❌ Failed to load reranking model: {e}")
            raise
    else:
        logger.info("⚠️  Reranking disabled – skipping model load")

    logger.info("=" * 60)
    logger.info("✅ IRIS Inference Server READY")
    logger.info("=" * 60)

    yield

    # ---- Shutdown cleanup ----
    logger.info("Shutting down IRIS Inference Server...")
    _embedding_model = None
    _reranker_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("IRIS Inference Server shutdown complete")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="IRIS Inference Server",
    version="1.0.0",
    description="Serves embedding and reranking ML models via HTTP for the IRIS Co-Pilot",
    lifespan=lifespan,
)


@app.post("/embeddings", response_model=EmbeddingResponse)
async def generate_embeddings(request: EmbeddingRequest):
    """Generate text embeddings using SentenceTransformer model"""
    if _embedding_model is None:
        raise HTTPException(status_code=503, detail="Embedding model not loaded yet")

    if not request.texts:
        return EmbeddingResponse(embeddings=[], dimension=EMBEDDING_DIMENSION, count=0)

    try:
        logger.debug(f"Generating embeddings for {len(request.texts)} texts (batch_size={request.batch_size})")

        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: _embedding_model.encode(
                request.texts,
                normalize_embeddings=request.normalize,
                batch_size=request.batch_size,
                show_progress_bar=False,
                convert_to_tensor=False,
            )
        )

        embeddings_list = embeddings.tolist()
        dim = len(embeddings_list[0]) if embeddings_list else EMBEDDING_DIMENSION

        logger.debug(f"Generated {len(embeddings_list)} embeddings of dimension {dim}")
        return EmbeddingResponse(
            embeddings=embeddings_list,
            dimension=dim,
            count=len(embeddings_list),
        )
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")


@app.post("/rerank", response_model=RerankResponse)
async def rerank_documents(request: RerankRequest):
    """Compute reranking scores for query-document pairs using cross-encoder model"""
    if _reranker_model is None:
        raise HTTPException(status_code=503, detail="Reranking model not loaded or disabled")

    if not request.documents:
        return RerankResponse(scores=[], count=0)

    try:
        pairs = [[request.query, doc] for doc in request.documents]
        logger.debug(f"Reranking {len(pairs)} query-document pairs")

        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(
            None,
            lambda: _reranker_model.predict(pairs)
        )

        # Handle single score vs list / numpy
        if hasattr(scores, "tolist"):
            scores = scores.tolist()

        if isinstance(scores, (int, float)):
            scores = [float(scores)]
        else:
            scores = [float(s) for s in scores]

        logger.debug(f"Reranking complete – {len(scores)} scores computed")
        return RerankResponse(scores=scores, count=len(scores))
    except Exception as e:
        logger.error(f"Error during reranking: {e}")
        raise HTTPException(status_code=500, detail=f"Reranking failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint – reports model readiness"""
    embedding_loaded = _embedding_model is not None
    reranker_loaded = _reranker_model is not None
    all_ready = embedding_loaded and (reranker_loaded or not ENABLE_RERANKING)

    return {
        "status": "healthy" if all_ready else "loading",
        "embedding_model_loaded": embedding_loaded,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding_memory_bytes": _embedding_memory_bytes,
        "reranking_enabled": ENABLE_RERANKING,
        "reranking_model_loaded": reranker_loaded,
        "reranking_model_name": RERANKING_MODEL_NAME if ENABLE_RERANKING else None,
        "reranking_memory_bytes": _reranker_memory_bytes,
        "device": _device,
    }


@app.get("/")
async def root():
    """Root endpoint with basic API information"""
    return {
        "service": "IRIS Inference Server",
        "version": "1.0.0",
        "health": "/health",
        "endpoints": ["/embeddings", "/rerank"],
    }


if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting IRIS Inference Server on {HOST}:{PORT}")
    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        log_level="info",
        use_colors=False,
        log_config=None,
        timeout_keep_alive=1800,
    )
