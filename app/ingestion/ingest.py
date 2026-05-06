"""
Document ingestion pipeline: OpenAlex works → ChromaDB vectors.
Handles deduplication, chunking, metadata extraction, and Semantic Scholar fallback.
Processes papers in parallel for performance.
"""

import logging
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.ingestion.openalex import search_works, search_works_paginated, reconstruct_abstract
from app.ingestion.schema import PaperChunk
from app.retrieval.vectorstore import get_collection, add_documents
from app.retrieval.chunking import chunk_abstract, chunk_fulltext

logger = logging.getLogger(__name__)

_MAX_WORKERS = 8

def _process_single_work(
    work: dict,
    existing_ids: set,
) -> Optional[tuple[list[str], list[dict], list[str]]]:
    """
    Process a single OpenAlex work into chunk data without writing to ChromaDB.

    This function is designed to be safe for concurrent execution — it performs
    only reads (HTTP requests) and pure computation (chunking), never writes.

    Args:
        work: OpenAlex work dict
        existing_ids: Set of chunk IDs already in ChromaDB (for deduplication)

    Returns:
        Tuple of (texts, metadatas, ids) or None if paper should be skipped
    """
    paper_id = work.get("id", "")
    if not paper_id:
        return None

    chunk_id = f"{paper_id}_chunk_0"
    if chunk_id in existing_ids:
        return None

    abstract = work.get("abstract", "")
    if not abstract:
        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))

    if not abstract or len(abstract.strip()) < 50:
        return None

    paper_chunk = PaperChunk.from_openalex_work(work, abstract, chunk_index=0)

    texts = [paper_chunk.chunk_text]
    metadatas = [paper_chunk.to_metadata_dict()]
    ids = [f"{paper_chunk.paper_id}_chunk_{paper_chunk.chunk_index}"]

    return (texts, metadatas, ids)

def ingest_from_query(
    query: str,
    year_from: int = 2015,
    max_results: int = 100,
    use_pagination: bool = True,
) -> int:
    """
    Ingest papers from OpenAlex into ChromaDB based on a search query.
    Papers are downloaded and processed in parallel for performance.

    Args:
        query: Search topic
        year_from: Minimum publication year
        max_results: Max papers to ingest
        use_pagination: Whether to paginate for large result sets

    Returns:
        Number of chunks successfully ingested
    """
    logger.info(f"Starting ingestion: query='{query}', year_from={year_from}, max={max_results}")

    if use_pagination and max_results > 50:
        works = search_works_paginated(query, year_from=year_from, total_results=max_results)
    else:
        works = search_works(query, year_from=year_from, max_results=max_results)

    if not works:
        logger.warning("No works found from OpenAlex.")
        return 0

    collection = get_collection()
    existing_ids: set = set()
    try:
        existing = collection.get(include=[])
        existing_ids = set(existing.get("ids", []))
    except Exception:
        pass

    logger.info(f"Processing {len(works)} papers in parallel (max {_MAX_WORKERS} workers)...")

    all_texts: list[str] = []
    all_metadatas: list[dict] = []
    all_ids: list[str] = []
    papers_processed = 0
    papers_skipped = 0

    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as executor:
        future_to_work = {
            executor.submit(_process_single_work, work, existing_ids): work
            for work in works
        }

        for future in as_completed(future_to_work):
            work = future_to_work[future]
            try:
                result = future.result()
                if result is None:
                    papers_skipped += 1
                    continue

                texts, metadatas, ids = result
                all_texts.extend(texts)
                all_metadatas.extend(metadatas)
                all_ids.extend(ids)
                papers_processed += 1

            except Exception as e:
                paper_id = work.get("id", "unknown")
                logger.error(f"Worker failed for paper {paper_id}: {e}")
                papers_skipped += 1

    chunks_ingested = 0
    if all_texts:
        try:
            add_documents(texts=all_texts, metadatas=all_metadatas, ids=all_ids)
            chunks_ingested = len(all_texts)
        except Exception as e:
            logger.error(f"Batch upsert failed: {e}")

    logger.info(
        f"Ingestion complete: {papers_processed} papers → {chunks_ingested} chunks "
        f"(skipped {papers_skipped})"
    )
    return chunks_ingested

def ingest_single_paper(work: dict) -> int:
    """
    Ingest a single OpenAlex work dict into ChromaDB.

    Returns:
        Number of chunks ingested
    """
    abstract = work.get("abstract", "")
    if not abstract:
        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))

    if not abstract or len(abstract.strip()) < 50:
        return 0

    paper_chunk = PaperChunk.from_openalex_work(work, abstract, chunk_index=0)

    try:
        add_documents(
            texts=[paper_chunk.chunk_text],
            metadatas=[paper_chunk.to_metadata_dict()],
            ids=[f"{paper_chunk.paper_id}_chunk_0"],
        )
        return 1
    except Exception as e:
        logger.error(f"Failed to ingest paper: {e}")
        return 0
