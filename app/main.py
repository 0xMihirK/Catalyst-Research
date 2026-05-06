"""
FastAPI application entrypoint.
Serves the REST API and mounts the static frontend.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.search import router as search_router
from app.api.chat import router as chat_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown events."""
    logger.info("=" * 60)
    logger.info("🔬 Catalyst Research Engine — Starting up")
    logger.info("=" * 60)

    try:
        from app.graph.graph import get_compiled_graph
        get_compiled_graph()
        logger.info("✅ LangGraph compiled successfully")
    except Exception as e:
        logger.warning(f"⚠️ LangGraph compilation deferred: {e}")

    yield

    logger.info("Catalyst Research Engine — Shutting down")

app = FastAPI(
    title="Catalyst Research Engine",
    description=(
        "AI-powered scientific research engine with "
        "Retrieval-Augmented Generation. "
        "Powered by LangGraph, LangChain, ChromaDB, and OpenAlex."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search_router, prefix="/api", tags=["Search"])
app.include_router(chat_router, prefix="/api", tags=["Chat"])

@app.get("/")
async def root():
    return {
        "name": "Catalyst Research Engine",
        "version": "0.1.0",
        "endpoints": {
            "search": "/api/search",
            "chat": "/api/chat",
            "stats": "/api/stats",
            "docs": "/docs",
        },
    }

@app.get("/api/stats")
async def get_stats():
    """Return vector store statistics."""
    try:
        from app.retrieval.vectorstore import get_collection_stats
        stats = get_collection_stats()
        return {"status": "ok", **stats}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/health")
async def health():
    return {"status": "healthy"}
