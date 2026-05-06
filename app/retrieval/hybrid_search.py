"""
Hybrid search: Dense (ChromaDB cosine) + Sparse (BM25) fused via EnsembleRetriever.
Dynamic alpha tuning based on query heuristics.
"""

import logging
from typing import Optional

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from app.retrieval.ensemble import EnsembleRetriever

from app.retrieval.vectorstore import get_vectorstore, build_chroma_where, get_collection
from app.config import HYBRID_ALPHA, RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)

_bm25_cache: Optional[BM25Retriever] = None
_bm25_cache_version: int = 0
_bm25_collection_version: int = 0

def _get_all_documents_for_bm25(collection_name: str = None) -> list[Document]:
    """
    Fetch all documents from ChromaDB to build the BM25 index.
    Returns LangChain Document objects with metadata.
    """
    collection = get_collection(collection_name)
    count = collection.count()

    if count == 0:
        return []

    batch_size = 5000
    all_docs = []

    for offset in range(0, count, batch_size):
        results = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )

        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        for doc_text, meta in zip(documents, metadatas):
            if doc_text:
                all_docs.append(Document(page_content=doc_text, metadata=meta or {}))

    logger.debug(f"Loaded {len(all_docs)} documents for BM25 index")
    return all_docs

def get_dense_retriever(
    top_k: int = None,
    where_filter: dict = None,
):
    """
    Get a ChromaDB dense (cosine similarity) retriever.
    """
    k = top_k or RETRIEVAL_TOP_K
    vectorstore = get_vectorstore()

    search_kwargs = {"k": k}
    if where_filter:
        search_kwargs["filter"] = where_filter

    return vectorstore.as_retriever(search_kwargs=search_kwargs)

def get_bm25_retriever(
    documents: list[Document] = None,
    top_k: int = None,
) -> Optional[BM25Retriever]:
    """
    Build a BM25 sparse retriever from the document corpus.
    Uses a module-level cache to avoid re-indexing on every call.
    """
    global _bm25_cache, _bm25_cache_version
    k = top_k or RETRIEVAL_TOP_K

    if documents is not None:
        if not documents:
            return None
        bm25 = BM25Retriever.from_documents(documents)
        bm25.k = k
        return bm25

    if _bm25_cache is not None and _bm25_cache_version == _bm25_collection_version:
        _bm25_cache.k = k
        logger.debug("BM25 cache hit — reusing existing index")
        return _bm25_cache

    all_docs = _get_all_documents_for_bm25()
    if not all_docs:
        logger.warning("No documents available for BM25 retriever")
        _bm25_cache = None
        return None

    bm25 = BM25Retriever.from_documents(all_docs)
    bm25.k = k
    _bm25_cache = bm25
    _bm25_cache_version = _bm25_collection_version
    logger.info(f"BM25 index rebuilt and cached ({len(all_docs)} docs, version={_bm25_cache_version})")
    return _bm25_cache

def invalidate_bm25_cache():
    """Called by vectorstore.add_documents() to invalidate the BM25 cache."""
    global _bm25_collection_version
    _bm25_collection_version += 1
    logger.debug(f"BM25 cache invalidated (new version={_bm25_collection_version})")

def get_hybrid_retriever(
    query: str = None,
    metadata_filters: dict = None,
    top_k: int = None,
    alpha: float = None,
) -> EnsembleRetriever:
    """
    Build a hybrid retriever combining dense + sparse search with RRF fusion.

    Args:
        query: Optional query for dynamic alpha tuning
        metadata_filters: ChromaDB where filters
        top_k: Number of results per retriever
        alpha: Dense weight (0=pure BM25, 1=pure dense). Auto-tuned if None.

    Returns:
        EnsembleRetriever with RRF fusion
    """
    k = top_k or RETRIEVAL_TOP_K

    where_filter = build_chroma_where(metadata_filters or {})

    dense = get_dense_retriever(top_k=k, where_filter=where_filter or None)

    bm25_docs = _get_all_documents_for_bm25()
    bm25 = get_bm25_retriever(documents=bm25_docs, top_k=k)

    if bm25 is None:
        logger.warning("BM25 retriever unavailable, using dense-only search")
        return dense

    if alpha is None:
        alpha = _auto_tune_alpha(query) if query else HYBRID_ALPHA

    sparse_weight = round(1.0 - alpha, 2)
    dense_weight = round(alpha, 2)

    logger.info(f"Hybrid retriever: sparse_weight={sparse_weight}, dense_weight={dense_weight}")

    return EnsembleRetriever(
        retrievers=[bm25, dense],
        weights=[sparse_weight, dense_weight],
    )

def _auto_tune_alpha(query: str) -> float:
    """
    Dynamically adjust dense vs sparse weight based on query heuristics.

    - Acronyms / uppercase terms (e.g., BRCA1, mTOR) → favor BM25 (lower alpha)
    - Broad conceptual queries → favor dense (higher alpha)
    """
    if not query:
        return HYBRID_ALPHA

    tokens = query.split()

    uppercase_count = sum(1 for t in tokens if t.isupper() and len(t) > 2)

    quote_count = query.count('"')

    if uppercase_count >= 2 or quote_count >= 2:
        return 0.3
    elif uppercase_count >= 1 or quote_count >= 1:
        return 0.5
    else:
        return 0.7
