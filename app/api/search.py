"""
Search API endpoint — POST /api/search
Executes the full LangGraph research pipeline.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.graph.graph import run_research_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()

class SearchRequest(BaseModel):
    """Request body for the search endpoint."""
    query: str = Field(..., description="Research question or search query", min_length=3)
    year_from: Optional[int] = Field(default=2015, description="Minimum publication year")
    year_to: Optional[int] = Field(default=None, description="Maximum publication year")
    study_types: Optional[list[str]] = Field(default=None, description="Filter by study types")
    min_citations: Optional[int] = Field(default=0, description="Minimum citation count")
    field_of_study: Optional[str] = Field(default=None, description="Filter by field of study")

class PaperResult(BaseModel):
    """A single paper in the search results."""
    paper_id: str
    title: str
    authors: str
    publication_year: int
    citation_count: int
    study_type: str
    source_url: str
    abstract_snippet: str

class SearchResponse(BaseModel):
    """Response from the search endpoint."""
    query: str
    synthesis: str
    consensus_data: dict
    papers: list[PaperResult]
    verification_flags: list[str]
    paper_count: int
    error: Optional[str] = None

@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Execute the full research pipeline:
    Query → Hybrid Retrieval → Re-ranking → Analysis → [Stance Detection] → Synthesis → Verification
    """
    logger.info(f"Search request: '{request.query[:80]}...'")

    filters = {}
    if request.year_from:
        filters["year_from"] = request.year_from
    if request.year_to:
        filters["year_to"] = request.year_to
    if request.study_types:
        filters["study_type"] = request.study_types
    if request.min_citations:
        filters["min_citations"] = request.min_citations
    if request.field_of_study:
        filters["field_of_study"] = request.field_of_study

    try:
        final_state = await run_research_pipeline(
            query=request.query,
            metadata_filters=filters,
        )

        synthesis = final_state.get("verified_synthesis", "") or final_state.get("raw_synthesis", "")
        top_papers = final_state.get("top_papers", [])

        papers = [
            PaperResult(
                paper_id=p.get("paper_id", ""),
                title=p.get("title", ""),
                authors=p.get("authors", ""),
                publication_year=p.get("publication_year", 0),
                citation_count=p.get("citation_count", 0),
                study_type=p.get("study_type", ""),
                source_url=p.get("source_url", ""),
                abstract_snippet=p.get("chunk_text", "")[:300],
            )
            for p in top_papers
        ]

        return SearchResponse(
            query=request.query,
            synthesis=synthesis,
            consensus_data=final_state.get("consensus_data", {}),
            papers=papers,
            verification_flags=final_state.get("verification_flags", []),
            paper_count=len(papers),
            error=final_state.get("error"),
        )

    except Exception as e:
        logger.error(f"Search pipeline error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ingest")
async def ingest_papers(query: str, max_results: int = 50, year_from: int = 2015):
    """Ingest papers from OpenAlex into ChromaDB."""
    try:
        from app.ingestion.ingest import ingest_from_query
        count = ingest_from_query(query=query, year_from=year_from, max_results=max_results)
        return {"status": "ok", "chunks_ingested": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
