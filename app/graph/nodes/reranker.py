"""
Reranker Node — Quality Re-Ranker.
Groups all chunks by paper, concatenates into full-context mega-strings,
then ranks unique papers by citation count + recency.
"""

import logging
from collections import defaultdict
from app.graph.state import ResearchState, PaperChunkState
from app.config import RERANKED_TOP_K

logger = logging.getLogger(__name__)

def reranker_node(state: ResearchState) -> dict:
    """
    Implements the quality funnel:
    1. Group all chunks by paper_id
    2. Concatenate chunk_text into a single mega-string per paper
    3. Rank unique papers by citation count + recency
    4. Return top N papers with full concatenated text
    """
    chunks = state.get("retrieved_chunks", [])

    if not chunks:
        logger.warning("Reranker: no chunks to re-rank")
        return {"top_papers": []}

    paper_groups: dict[str, list[PaperChunkState]] = defaultdict(list)
    for chunk in chunks:
        pid = chunk.get("paper_id", "")
        if pid:
            paper_groups[pid].append(chunk)

    merged_papers: list[PaperChunkState] = []
    for pid, group in paper_groups.items():
        representative = group[0]
        full_text = "\n\n".join(c.get("chunk_text", "") for c in group if c.get("chunk_text"))

        merged_papers.append(PaperChunkState(
            paper_id=pid,
            title=representative.get("title", ""),
            authors=representative.get("authors", ""),
            publication_year=int(representative.get("publication_year", 0)),
            citation_count=int(representative.get("citation_count", 0)),
            study_type=representative.get("study_type", "unknown"),
            chunk_text=full_text,
            source_url=representative.get("source_url", ""),
            field_of_study=representative.get("field_of_study", ""),
        ))

    def quality_score(paper: PaperChunkState) -> float:
        citations = paper.get("citation_count", 0)
        year = paper.get("publication_year", 2000)
        recency_tiebreaker = min(max((year - 2000) / 25.0, 0.0), 1.0) * 0.1
        return float(citations) + recency_tiebreaker

    ranked = sorted(merged_papers, key=quality_score, reverse=True)
    top_papers = ranked[:RERANKED_TOP_K]

    logger.info(
        f"Reranker: {len(chunks)} chunks → {len(merged_papers)} unique papers "
        f"→ top {len(top_papers)} selected (avg {sum(len(p.get('chunk_text','')) for p in top_papers)//max(len(top_papers),1)} chars/paper)"
    )

    return {"top_papers": top_papers}
