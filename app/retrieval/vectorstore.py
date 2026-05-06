"""
ChromaDB vector store management.
Handles client initialization, collection management, and metadata filter building.
"""

import logging
from typing import Optional

import chromadb
from langchain_chroma import Chroma

from app.config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME
from app.retrieval.embeddings import get_embedding_model

logger = logging.getLogger(__name__)

_chroma_client = None
_langchain_vectorstore = None

def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create the persistent ChromaDB client."""
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        logger.info(f"ChromaDB client initialized at: {CHROMA_PERSIST_DIR}")
    return _chroma_client

def get_collection(collection_name: str = None) -> chromadb.Collection:
    """Get or create a ChromaDB collection."""
    name = collection_name or CHROMA_COLLECTION_NAME
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )
    logger.debug(f"Collection '{name}' has {collection.count()} documents")
    return collection

def get_vectorstore(collection_name: str = None) -> Chroma:
    """
    Get or create a LangChain Chroma vectorstore wrapper.
    Uses the embedding model from config.
    """
    global _langchain_vectorstore
    if _langchain_vectorstore is None:
        name = collection_name or CHROMA_COLLECTION_NAME
        embedding = get_embedding_model()
        _langchain_vectorstore = Chroma(
            collection_name=name,
            embedding_function=embedding,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        logger.info(f"LangChain Chroma vectorstore initialized: {name}")
    return _langchain_vectorstore

def add_documents(
    texts: list[str],
    metadatas: list[dict],
    ids: list[str],
    collection_name: str = None,
) -> None:
    """
    Add documents to ChromaDB with metadata.
    Uses the raw ChromaDB client for direct control.
    """
    collection = get_collection(collection_name)

    clean_metadatas = []
    for meta in metadatas:
        clean = {}
        for k, v in meta.items():
            if v is None:
                clean[k] = ""
            elif isinstance(v, (str, int, float, bool)):
                clean[k] = v
            else:
                clean[k] = str(v)
        clean_metadatas.append(clean)

    import time
    from tenacity import retry, stop_after_attempt, wait_exponential
    
    embedding_model = get_embedding_model()
    batch_size = 16
    embeddings = []
    
    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=60))
    def embed_with_retry(batch_texts):
        return embedding_model.embed_documents(batch_texts)
    
    logger.info(f"Embedding {len(texts)} chunks in batches of {batch_size}...")
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            batch_embeddings = embed_with_retry(batch)
            embeddings.extend(batch_embeddings)
            if len(texts) > batch_size:
                time.sleep(1.0)
        except Exception as e:
            logger.error(f"Critical failure embedding batch {i//batch_size} after retries: {e}")
            raise e

    collection.upsert(
        documents=texts,
        embeddings=embeddings,
        metadatas=clean_metadatas,
        ids=ids,
    )
    logger.debug(f"Upserted {len(texts)} documents to collection")

    try:
        from app.retrieval.hybrid_search import invalidate_bm25_cache
        invalidate_bm25_cache()
    except ImportError:
        pass

def build_chroma_where(filters: dict) -> dict:
    """
    Convert user filter dict to ChromaDB where clause syntax.

    Supported filter keys:
        - year_from: int — publication_year >= value
        - year_to: int — publication_year <= value
        - min_citations: int — citation_count >= value
        - study_type: list[str] — study_type in values
        - field_of_study: str — exact match

    Returns:
        ChromaDB where clause dict (can be empty)
    """
    clauses = []

    if "year_from" in filters and filters["year_from"]:
        clauses.append({"publication_year": {"$gte": int(filters["year_from"])}})

    if "year_to" in filters and filters["year_to"]:
        clauses.append({"publication_year": {"$lte": int(filters["year_to"])}})

    if "min_citations" in filters and filters["min_citations"]:
        clauses.append({"citation_count": {"$gte": int(filters["min_citations"])}})

    if "study_type" in filters and filters["study_type"]:
        types = filters["study_type"]
        if isinstance(types, list) and len(types) > 0:
            if len(types) == 1:
                clauses.append({"study_type": {"$eq": types[0]}})
            else:
                clauses.append({"study_type": {"$in": types}})

    if "field_of_study" in filters and filters["field_of_study"]:
        clauses.append({"field_of_study": {"$eq": filters["field_of_study"]}})

    if len(clauses) == 0:
        return {}
    elif len(clauses) == 1:
        return clauses[0]
    else:
        return {"$and": clauses}

def get_collection_stats(collection_name: str = None) -> dict:
    """Return basic stats about the collection."""
    collection = get_collection(collection_name)
    count = collection.count()
    return {
        "collection_name": collection.name,
        "document_count": count,
        "persist_directory": CHROMA_PERSIST_DIR,
    }

def clear_collection(collection_name: str = None) -> None:
    """
    Completely clear all documents from the ChromaDB collection.
    """
    global _langchain_vectorstore
    client = get_chroma_client()
    name = collection_name or CHROMA_COLLECTION_NAME
    try:
        client.delete_collection(name=name)
        _langchain_vectorstore = None
        logger.info(f"Collection '{name}' successfully deleted and cache cleared.")
    except Exception as e:
        logger.warning(f"Error clearing collection (it may not exist): {e}")
