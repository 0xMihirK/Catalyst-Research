"""
run_evaluation.py — Full Pipeline Evaluation Harness.

Methodology
-----------
For each test query:
  1. Call OpenAlex to retrieve a pool of candidate papers (the "universe").
  2. Use an LLM-as-Judge to label EVERY candidate paper as relevant / not-relevant
     to the query (ground-truth).
  3. Run the pipeline's own relevance guard (`is_relevant`) over the same universe.
  4. Compare pipeline labels vs. judge labels to compute TP/FP/FN/TN.
  5. Compute Precision, Recall, F1, Accuracy, P@10, and 11-pt PR-curve.
  6. Save all raw data + metrics to JSON.
  7. Generate plots.

Rate-limit handling
-------------------
- Gemini Free Tier allows ~15 RPM for text generation.
- We sleep 5 seconds between LLM judge calls.
- If a 429 is received, we exponential-backoff retry up to 5 times.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from app.ingestion.openalex import search_works
from app.graph.nodes.retriever import is_relevant
from evaluation.metrics import compute_all_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluation")

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

EVAL_DIR   = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
PLOTS_DIR  = RESULTS_DIR / "plots"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_QUERIES = [
    {
        "query": "What is the impact of microplastics on human embryonic development?",
        "keywords": "microplastics embryonic development",
        "domain": "Environmental Toxicology",
    },
    {
        "query": "Does intermittent fasting improve insulin resistance in type 2 diabetes?",
        "keywords": "intermittent fasting insulin resistance diabetes",
        "domain": "Metabolic Medicine",
    },
    {
        "query": "Can CRISPR gene editing cure sickle cell disease?",
        "keywords": "CRISPR gene editing sickle cell",
        "domain": "Genetics / Gene Therapy",
    },
    {
        "query": "What role does gut microbiome play in Alzheimer's disease?",
        "keywords": "gut microbiome Alzheimer's disease",
        "domain": "Neuroscience",
    },
    {
        "query": "Is transcranial magnetic stimulation effective for treatment-resistant depression?",
        "keywords": "transcranial magnetic stimulation depression",
        "domain": "Psychiatry / Neurostimulation",
    },
]

UNIVERSE_SIZE = 30

def _get_judge_llm():
    """Return a Gemini LLM instance at temperature 0 for deterministic judging."""
    from app.models.llm_factory import get_llm
    return get_llm(temperature=0.0)

def _extract_content(result) -> str:
    """Safely extract string content from LLM response (handles list bug)."""
    content = result.content if hasattr(result, "content") else str(result)
    if isinstance(content, list):
        content = " ".join(
            c.get("text", "") if isinstance(c, dict) else str(c)
            for c in content
        )
    return content.strip()

async def judge_relevance(
    query: str,
    title: str,
    abstract: str,
    llm,
    max_retries: int = 5,
) -> bool:
    """
    Ask the LLM to judge whether a paper is relevant to the query.

    Returns True if the judge says "YES", False otherwise.
    Retries with exponential backoff on rate-limit errors.
    """
    if not abstract or len(abstract.strip()) < 20:
        return False

    prompt = (
        "You are a scientific relevance assessor. Given a research query and a paper's "
        "title + abstract, determine whether the paper is DIRECTLY RELEVANT to answering "
        "the research query.\n\n"
        "Respond with EXACTLY one word: YES or NO.\n\n"
        f"Research Query: {query}\n\n"
        f"Paper Title: {title}\n"
        f"Paper Abstract: {abstract[:1500]}\n\n"
        "Is this paper directly relevant to the research query? (YES/NO):"
    )

    for attempt in range(max_retries):
        try:
            result = await llm.ainvoke(prompt)
            answer = _extract_content(result).upper()
            return answer.startswith("YES")
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                wait = min(2 ** (attempt + 1) * 5, 120)
                logger.warning(f"Rate limited (attempt {attempt+1}/{max_retries}). Sleeping {wait}s...")
                await asyncio.sleep(wait)
            else:
                logger.error(f"Judge LLM error: {e}")
                return False
    logger.error("Judge LLM: exhausted all retries.")
    return False

async def evaluate_single_query(
    query_spec: dict,
    llm,
    inter_call_delay: float = 5.0,
) -> dict:
    """
    Evaluate one query end-to-end.

    Steps:
      1. Fetch candidate papers from OpenAlex.
      2. For each paper, get LLM-judge ground-truth label.
      3. Run pipeline's `is_relevant()` function on each paper.
      4. Compare and compute metrics.
    """
    query = query_spec["query"]
    keywords = query_spec["keywords"]
    domain = query_spec["domain"]

    logger.info(f"{'='*70}")
    logger.info(f"EVALUATING: {query}")
    logger.info(f"Domain: {domain}  |  Keywords: {keywords}")
    logger.info(f"{'='*70}")

    logger.info(f"Fetching {UNIVERSE_SIZE} candidate papers from OpenAlex...")
    candidates = search_works(query=keywords, year_from=2015, max_results=UNIVERSE_SIZE)
    logger.info(f"OpenAlex returned {len(candidates)} papers.")

    if not candidates:
        logger.warning("No candidates returned — skipping query.")
        return {
            "query": query,
            "keywords": keywords,
            "domain": domain,
            "candidates_fetched": 0,
            "metrics": {
                "precision": 0, "recall": 0, "f1_score": 0,
                "accuracy": 0, "precision_at_10": 0,
                "true_positives": 0, "false_positives": 0, "false_negatives": 0,
                "total_retrieved": 0, "total_relevant": 0, "pr_curve": [],
            },
            "paper_labels": [],
        }

    logger.info("Running LLM-as-Judge for ground-truth relevance labels...")
    paper_labels: list[dict] = []

    for i, work in enumerate(candidates):
        title = work.get("title", "")
        abstract = work.get("abstract", "")
        paper_id = work.get("id", f"unknown_{i}")

        judge_label = await judge_relevance(query, title, abstract, llm)

        pipeline_label = is_relevant(work, keywords)

        paper_labels.append({
            "rank": i + 1,
            "paper_id": paper_id,
            "title": title,
            "abstract_snippet": (abstract or "")[:300],
            "judge_relevant": judge_label,
            "pipeline_relevant": pipeline_label,
        })

        logger.info(
            f"  [{i+1:2d}/{len(candidates)}]  "
            f"Judge={'YES' if judge_label else 'NO ':3s}  "
            f"Pipeline={'YES' if pipeline_label else 'NO ':3s}  "
            f"| {title[:60]}{'…' if len(title)>60 else ''}"
        )

        if i < len(candidates) - 1:
            await asyncio.sleep(inter_call_delay)

    total_relevant = sum(1 for p in paper_labels if p["judge_relevant"])

    pipeline_relevance_list = [p["pipeline_relevant"] for p in paper_labels]

    tp = sum(1 for p in paper_labels if p["pipeline_relevant"] and p["judge_relevant"])
    fp = sum(1 for p in paper_labels if p["pipeline_relevant"] and not p["judge_relevant"])
    fn = sum(1 for p in paper_labels if not p["pipeline_relevant"] and p["judge_relevant"])
    tn = sum(1 for p in paper_labels if not p["pipeline_relevant"] and not p["judge_relevant"])

    retrieved_items_judge_labels = [
        p["judge_relevant"]
        for p in paper_labels
        if p["pipeline_relevant"]
    ]

    metrics = compute_all_metrics(retrieved_items_judge_labels, total_relevant)
    total = tp + fp + fn + tn
    metrics["accuracy"] = round((tp + tn) / total, 4) if total > 0 else 0.0
    metrics["true_positives"] = tp
    metrics["false_positives"] = fp
    metrics["false_negatives"] = fn
    metrics["true_negatives"] = tn
    metrics["total_relevant"] = total_relevant
    metrics["total_retrieved"] = sum(1 for p in paper_labels if p["pipeline_relevant"])

    logger.info(f"\n  RESULTS for '{query[:50]}…':")
    logger.info(f"    Total candidates: {len(candidates)}")
    logger.info(f"    Judge relevant (ground truth): {total_relevant}")
    logger.info(f"    Pipeline retrieved: {metrics['total_retrieved']}")
    logger.info(f"    TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    logger.info(f"    Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  F1={metrics['f1_score']:.4f}")
    logger.info(f"    Accuracy={metrics['accuracy']:.4f}  P@10={metrics['precision_at_10']:.4f}")

    return {
        "query": query,
        "keywords": keywords,
        "domain": domain,
        "candidates_fetched": len(candidates),
        "metrics": metrics,
        "paper_labels": paper_labels,
    }

async def run_full_evaluation():
    """Run evaluation across all test queries and save results."""

    llm = _get_judge_llm()

    all_results: list[dict] = []

    for idx, query_spec in enumerate(TEST_QUERIES):
        logger.info(f"\n\n{'━'*80}")
        logger.info(f"  Query {idx+1} / {len(TEST_QUERIES)}")
        logger.info(f"{'━'*80}\n")

        result = await evaluate_single_query(query_spec, llm, inter_call_delay=5.0)
        all_results.append(result)

        if idx < len(TEST_QUERIES) - 1:
            logger.info("Cooling down 15 seconds before next query...")
            await asyncio.sleep(15)

    metric_keys = ["precision", "recall", "f1_score", "accuracy", "precision_at_10"]
    macro_avg = {}
    for key in metric_keys:
        values = [r["metrics"][key] for r in all_results]
        macro_avg[key] = round(sum(values) / len(values), 4) if values else 0.0

    output = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "num_queries": len(all_results),
        "universe_size_per_query": UNIVERSE_SIZE,
        "judge_model": "gemini-3.1-flash-lite-preview",
        "macro_averages": macro_avg,
        "per_query_results": all_results,
    }

    results_path = RESULTS_DIR / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"\nResults saved to: {results_path}")

    from evaluation.plot_results import generate_all_plots
    generate_all_plots(str(results_path), str(PLOTS_DIR))

    logger.info(f"\n{'═'*70}")
    logger.info(f"  EVALUATION COMPLETE — MACRO AVERAGES")
    logger.info(f"{'═'*70}")
    for key, val in macro_avg.items():
        logger.info(f"    {key:20s}  {val:.4f}")
    logger.info(f"{'═'*70}\n")

if __name__ == "__main__":
    asyncio.run(run_full_evaluation())
