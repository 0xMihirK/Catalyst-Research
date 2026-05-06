"""
Retriever Node — Literature Retriever.
Executes hybrid BM25 + dense search with metadata filtering.
Downloads and parses papers in parallel for performance.
Does NOT generate prose. Returns structured chunks only.
"""

import asyncio
import logging
from typing import Optional

from app.graph.state import ResearchState, PaperChunkState
from app.retrieval.hybrid_search import get_hybrid_retriever
from app.ingestion.openalex import search_works, search_works_paginated
from app.ingestion.schema import PaperChunk
from app.retrieval.vectorstore import get_collection, add_documents
from app.config import RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)

_DOWNLOAD_SEMAPHORE_LIMIT = 8

def is_relevant(work: dict, query_keywords: str) -> bool:
    """Check if the work is strictly related to the research query's core entities."""
    title = (work.get("title") or "").lower()
    abstract = (work.get("abstract") or "").lower()
    
    keywords = [k.lower() for k in query_keywords.split() if len(k) > 3]
    if not keywords:
        return True
        
    combined_text = f"{title} {abstract}"
    matches = sum(1 for k in keywords if k in combined_text)
    
    return (matches / len(keywords)) >= 0.5

async def _process_single_paper(
    work: dict,
    semaphore: asyncio.Semaphore,
) -> Optional[tuple[list[str], list[dict], list[str]]]:
    """
    Download, parse, and chunk a single paper concurrently.

    Runs blocking I/O (PDF download, Semantic Scholar fallback) in the
    thread pool via asyncio.to_thread so the event loop stays free.

    Returns:
        Tuple of (texts, metadatas, ids) for the paper's chunks,
        or None if the paper could not be processed.
    """
    from app.ingestion.pdf_parser import fetch_and_parse_pdf
    from app.retrieval.chunking import chunk_fulltext, chunk_abstract

    pid = work.get("id", "")
    if not pid:
        return None

    async with semaphore:
        try:
            full_text = None
            oa_info = work.get("open_access") or {}

            if oa_info.get("is_oa"):
                oa_url = oa_info.get("oa_url", "")
                if oa_url and (".pdf" in oa_url.lower() or "pdf" in oa_url.lower()):
                    logger.info(f"[parallel] Downloading PDF: {oa_url}")
                    full_text = await asyncio.to_thread(
                        fetch_and_parse_pdf, oa_url, 10.0
                    )

            if full_text:
                segments = chunk_fulltext(full_text)
                logger.info(f"[parallel] Chunked full text → {len(segments)} segments for {pid}")
            else:
                abstract = work.get("abstract", "")
                if not abstract or len(abstract.strip()) < 50:
                    return None
                segments = chunk_abstract(abstract)

            texts, metadatas, ids = [], [], []
            for idx, text_segment in enumerate(segments):
                chunk = PaperChunk.from_openalex_work(work, text_segment, chunk_index=idx)
                texts.append(chunk.chunk_text)
                metadatas.append(chunk.to_metadata_dict())
                ids.append(f"{chunk.paper_id}_chunk_{idx}")

            return (texts, metadatas, ids)

        except Exception as e:
            logger.warning(f"[parallel] Failed to process paper {pid}: {e}")
            return None

async def retriever_node(state: ResearchState) -> dict:
    query = state.get("user_query") or state.get("query", "")
    filters = state.get("metadata_filters", {})
    top_k = int(filters.get("max_results", RETRIEVAL_TOP_K))

    from app.models.llm_factory import get_llm

    try:
        temp = filters.get("llm_temperature", 0.0)
        llm = get_llm(temperature=temp)
        prompt = (
            "You are an expert scientific data engineer building a highly optimized boolean search query for an academic database (OpenAlex/PubMed).\n"
            "Your task is to extract the 2 to 4 most critical scientific nouns or phenomenological keywords from the user's query.\n\n"
            "STRICT RULES:\n"
            "1. Output ONLY the raw keywords separated by spaces. No punctuation, no quotes, no conversational text.\n"
            "2. Strip out all generic words (e.g., 'good', 'bad', 'impact', 'effect', 'study', 'research', 'analysis'). DO NOT strip out species/organisms (e.g., 'human', 'mice') or specific medical qualifiers (e.g., 'treatment-resistant').\n"
            "3. Focus purely on the core mechanism, substance, or target of the research.\n\n"
            "EXAMPLES:\n"
            "User: \"What is the impact of microplastics on human embryonic development?\"\n"
            "Output: microplastics embryonic development\n\n"
            "User: \"Is creatine good for muscle building?\"\n"
            "Output: creatine muscle hypertrophy\n\n"
            "User: \"Can transcranial magnetic stimulation treat severe depression?\"\n"
            "Output: transcranial magnetic stimulation depression\n\n"
            "User: \"Do LLMs exhibit theory of mind capabilities?\"\n"
            "Output: LLMs theory of mind\n\n"
            f"Query: {query}\n"
            "Output:"
        )
        res_corr = await llm.ainvoke(prompt)
        content = res_corr.content
        if isinstance(content, list):
            content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
        raw_text = content.replace("*", "").replace("#", "").strip()
        corrected_query = " ".join(raw_text.split()[:5])
    except Exception as e:
        logger.error(f"Keyword extraction failed: {e}")
        corrected_query = query

    logger.info(f"Retriever: query='{query[:50]}...', keywords='{corrected_query}'")

    openalex_works = []
    seen_ids: set[str] = set()
    retry_count = 0
    max_retries = 2
    current_keywords = corrected_query
    
    while retry_count <= max_retries:
        try:
            year_from = filters.get("year_from", 2015)
            fetch_count = top_k * 3
            
            if fetch_count > 50:
                raw_works = search_works_paginated(
                    query=current_keywords,
                    year_from=year_from,
                    total_results=fetch_count,
                )
            else:
                raw_works = search_works(
                    query=current_keywords,
                    year_from=year_from,
                    max_results=fetch_count,
                )
            
            batch_relevant = [w for w in raw_works if is_relevant(w, corrected_query)]
            
            for work in batch_relevant:
                wid = work.get("id", "")
                if wid and wid not in seen_ids:
                    seen_ids.add(wid)
                    openalex_works.append(work)
            
            if len(openalex_works) >= max(5, top_k // 2) or retry_count == max_retries:
                break
                
            retry_count += 1
            logger.info(f"Insufficient relevant results ({len(openalex_works)}). Retrying with broader keywords...")
            
            expand_prompt = (
                "The following scientific keywords were too restrictive. "
                f"Keywords: {current_keywords}\n"
                "Provide 3-5 broader scientific keywords to find more relevant papers. "
                "Output ONLY the keywords, separated by spaces."
            )
            res_expand = await llm.ainvoke(expand_prompt)
            content = res_expand.content
            if isinstance(content, list):
                content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
            current_keywords = content.strip()
        except Exception as e:
            logger.error(f"OpenAlex retrieval loop error: {e}")
            break

    logger.info(f"Relevance Guard finalized {len(openalex_works)} papers after {retry_count} retries.")

    try:
        semaphore = asyncio.Semaphore(_DOWNLOAD_SEMAPHORE_LIMIT)
        works_to_process = [w for w in openalex_works[:top_k] if w.get("id")]

        logger.info(f"Starting parallel download of {len(works_to_process)} papers (max {_DOWNLOAD_SEMAPHORE_LIMIT} concurrent)...")

        tasks = [
            _process_single_paper(work, semaphore)
            for work in works_to_process
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        new_texts = []
        new_metadatas = []
        new_ids = []
        papers_succeeded = 0

        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"[parallel] Worker exception: {result}")
                continue
            if result is None:
                continue
            texts, metadatas, ids = result
            new_texts.extend(texts)
            new_metadatas.extend(metadatas)
            new_ids.extend(ids)
            papers_succeeded += 1

        logger.info(f"Parallel download complete: {papers_succeeded}/{len(works_to_process)} papers yielded {len(new_texts)} chunks")

        if new_texts:
            try:
                add_documents(texts=new_texts, metadatas=new_metadatas, ids=new_ids)
                logger.info(f"Batch-ingested {len(new_texts)} chunks into ChromaDB")
            except Exception as e:
                logger.warning(f"Failed to batch-ingest into ChromaDB: {e}")

    except Exception as e:
        logger.warning(f"Parallel processing error: {e}")

    final_chunks: list[PaperChunkState] = []
    
    active_paper_ids = [w.get("id", "") for w in openalex_works if w.get("id")]
    if active_paper_ids:
        filters["paper_id"] = {"$in": active_paper_ids}
    else:
        logger.warning("No active OpenAlex IDs mapped. Bypassing Chroma historical scrape.")
        return {"retrieved_chunks": [], "top_papers": []}

    try:
        collection = get_collection()
        if collection.count() > 0:
            retriever = get_hybrid_retriever(
                query=corrected_query,
                metadata_filters=filters,
                top_k=top_k * 5,
                alpha=filters.get("hybrid_alpha")
            )
            docs = await retriever.ainvoke(corrected_query)

            seen_papers = set()
            for doc in docs:
                meta = doc.metadata or {}
                pid = meta.get("paper_id", "")
                if pid and pid in active_paper_ids:
                    final_chunks.append(PaperChunkState(
                        paper_id=pid,
                        title=meta.get("title", ""),
                        authors=meta.get("authors", ""),
                        publication_year=int(meta.get("publication_year", 0)),
                        citation_count=int(meta.get("citation_count", 0)),
                        study_type=meta.get("study_type", "unknown"),
                        chunk_text=doc.page_content,
                        source_url=meta.get("source_url", ""),
                        field_of_study=meta.get("field_of_study", ""),
                    ))
                    seen_papers.add(pid)
                    if len(seen_papers) >= top_k * 3:
                        break
            logger.info(f"Hybrid retrieval mapped {len(final_chunks)} chunks representing {len(seen_papers)} unique papers")
    except Exception as e:
        logger.error(f"ChromaDB contextual search error: {e}")

    return {"retrieved_chunks": final_chunks}
