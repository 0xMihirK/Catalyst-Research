"""
run_pipeline_evaluation.py — End-to-End Pipeline Retrieval Evaluation.

Evaluates the actual output of the Hybrid RAG + BM25 + Reranker pipeline 
against the LLM-Judge ground truth.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from app.ingestion.openalex import search_works
from app.graph.nodes.retriever import is_relevant, _process_single_paper
from app.retrieval.vectorstore import clear_collection, add_documents, get_collection
from app.retrieval.hybrid_search import get_hybrid_retriever
from app.graph.state import PaperChunkState
from app.graph.nodes.reranker import reranker_node
from evaluation.metrics import compute_all_metrics
from evaluation.run_evaluation import _get_judge_llm, judge_relevance, TEST_QUERIES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline_evaluation")
logging.getLogger("httpx").setLevel(logging.WARNING)

EVAL_DIR   = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
PLOTS_DIR  = RESULTS_DIR / "plots"

RETRIEVAL_TOP_K = 20
CACHE_PATH = RESULTS_DIR / "judge_cache.json"

if CACHE_PATH.exists():
    with open(CACHE_PATH, "r") as f:
        _JUDGE_CACHE = json.load(f)
else:
    _JUDGE_CACHE = {}

def save_cache():
    with open(CACHE_PATH, "w") as f:
        json.dump(_JUDGE_CACHE, f, indent=2)

async def cached_judge_relevance(query: str, title: str, abstract: str, llm, pid: str) -> tuple[bool, bool]:
    cache_key = f"{query}::{pid}"
    if cache_key in _JUDGE_CACHE:
        return _JUDGE_CACHE[cache_key], True
    
    is_rel = await judge_relevance(query, title, abstract, llm)
    _JUDGE_CACHE[cache_key] = is_rel
    save_cache()
    return is_rel, False

async def evaluate_single_query(
    query_spec: dict,
    llm,
    inter_call_delay: float = 5.0,
) -> dict:
    query = query_spec["query"]
    domain = query_spec["domain"]

    logger.info(f"\n{'='*70}\nEVALUATING: {query}\nDomain: {domain}\n{'='*70}")

    prompt = (
        "You are an expert scientific data engineer building a highly optimized boolean search query for an academic database (OpenAlex/PubMed).\n"
        "Your task is to extract the 2 to 4 most critical scientific nouns or phenomenological keywords from the user's query.\n\n"
        "STRICT RULES:\n"
        "1. Output ONLY the raw keywords separated by spaces. No punctuation, no quotes, no conversational text.\n"
        "2. Strip out all generic words (e.g., 'good', 'bad', 'impact', 'effect', 'study', 'research', 'analysis'). DO NOT strip out species/organisms (e.g., 'human', 'mice') or specific medical qualifiers (e.g., 'treatment-resistant').\n"
        "3. Focus purely on the core mechanism, substance, or target of the research.\n\n"
        f"Query: {query}\nOutput:"
    )
    res_corr = await llm.ainvoke(prompt)
    content = res_corr.content if hasattr(res_corr, "content") else str(res_corr)
    if isinstance(content, list):
        content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
    corrected_query = " ".join(content.replace("*", "").replace("#", "").strip().split()[:5])
    logger.info(f"Pipeline Extracted Keywords: {corrected_query}")

    UNIVERSE_SIZE = 30
    candidates = search_works(query=corrected_query, year_from=2015, max_results=UNIVERSE_SIZE)
    logger.info(f"OpenAlex returned {len(candidates)} candidates.")

    if not candidates:
        return {"query": query, "metrics": {"precision": 0, "recall": 0, "f1_score": 0, "accuracy": 0, "precision_at_10": 0}}

    paper_labels = []
    for i, work in enumerate(candidates):
        title = work.get("title", "")
        abstract = work.get("abstract", "")
        pid = work.get("id", f"unknown_{i}")
        
        is_rel, was_cached = await cached_judge_relevance(query, title, abstract, llm, pid)
        paper_labels.append({"paper_id": pid, "judge_relevant": is_rel, "title": title})
        
        logger.info(f"  [{i+1}/{len(candidates)}] Judge={'YES' if is_rel else 'NO '} | {title[:60]}")
        if not was_cached and i < len(candidates) - 1:
            await asyncio.sleep(inter_call_delay)

    total_relevant = sum(1 for p in paper_labels if p["judge_relevant"])

    clear_collection()
    
    batch_relevant = [w for w in candidates if is_relevant(w, corrected_query)]
    logger.info(f"Relevance Guard passed {len(batch_relevant)}/{len(candidates)} papers.")

    if batch_relevant:
        semaphore = asyncio.Semaphore(5)
        tasks = [_process_single_paper(w, semaphore) for w in batch_relevant]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        new_texts, new_metadatas, new_ids = [], [], []
        for r in results:
            if isinstance(r, tuple) and len(r) == 3:
                new_texts.extend(r[0])
                new_metadatas.extend(r[1])
                new_ids.extend(r[2])
                
        if new_texts:
            add_documents(new_texts, new_metadatas, new_ids)
            logger.info(f"Ingested {len(new_texts)} chunks into ChromaDB.")

    retrieved_chunks = []
    active_ids = [w.get("id") for w in batch_relevant if w.get("id")]
    if active_ids and get_collection().count() > 0:
        retriever = get_hybrid_retriever(query=corrected_query, top_k=RETRIEVAL_TOP_K * 5)
        docs = await retriever.ainvoke(corrected_query)
        seen = set()
        for doc in docs:
            pid = doc.metadata.get("paper_id")
            if pid and pid in active_ids:
                retrieved_chunks.append(PaperChunkState(
                    paper_id=pid,
                    title=doc.metadata.get("title", ""),
                    chunk_text=doc.page_content,
                    citation_count=int(doc.metadata.get("citation_count", 0)),
                    publication_year=int(doc.metadata.get("publication_year", 0))
                ))
                seen.add(pid)
                if len(seen) >= RETRIEVAL_TOP_K * 3:
                    break

    reranker_result = reranker_node({"retrieved_chunks": retrieved_chunks})
    top_papers = reranker_result.get("top_papers", [])
    
    top_papers = top_papers[:RETRIEVAL_TOP_K]
    logger.info(f"Pipeline surfaced {len(top_papers)} final papers.")

    pipeline_retrieved_ids = {p.get("paper_id") for p in top_papers}
    
    tp = sum(1 for p in paper_labels if p["paper_id"] in pipeline_retrieved_ids and p["judge_relevant"])
    fp = sum(1 for p in paper_labels if p["paper_id"] in pipeline_retrieved_ids and not p["judge_relevant"])
    fn = sum(1 for p in paper_labels if p["paper_id"] not in pipeline_retrieved_ids and p["judge_relevant"])
    tn = sum(1 for p in paper_labels if p["paper_id"] not in pipeline_retrieved_ids and not p["judge_relevant"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0

    metrics = {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": accuracy,
        "precision_at_10": precision,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "total_relevant": total_relevant,
        "total_retrieved": len(top_papers)
    }

    logger.info(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    return {
        "query": query,
        "domain": domain,
        "extracted_keywords": corrected_query,
        "metrics": metrics,
        "paper_labels": paper_labels
    }

async def main():
    llm = _get_judge_llm()
    all_results = []

    for query_spec in TEST_QUERIES:
        result = await evaluate_single_query(query_spec, llm)
        all_results.append(result)
        await asyncio.sleep(10)

    macro_avg = {}
    for key in ["precision", "recall", "f1_score", "accuracy", "precision_at_10"]:
        vals = [r["metrics"][key] for r in all_results]
        macro_avg[key] = sum(vals) / len(vals) if vals else 0.0

    output = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "num_queries": len(all_results),
        "macro_averages": macro_avg,
        "per_query_results": all_results,
    }

    out_path = RESULTS_DIR / "pipeline_evaluation_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Results saved to {out_path}")

    from evaluation.plot_results import generate_all_plots
    generate_all_plots(str(out_path), str(PLOTS_DIR))

if __name__ == "__main__":
    asyncio.run(main())
