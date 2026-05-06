"""
Data models and metadata schema for the Catalyst Research pipeline.
Defines PaperChunk (Pydantic) for validation and PaperChunkDict (TypedDict) for LangGraph state.
"""

from typing import Optional
from pydantic import BaseModel, Field

class PaperMetadata(BaseModel):
    """Metadata schema for a single paper — stored in ChromaDB metadata."""
    paper_id: str = Field(..., description="Unique identifier (OpenAlex ID or DOI)")
    title: str = Field(default="", description="Full title of the scholarly work")
    authors: str = Field(default="", description="Concatenated primary authors")
    publication_year: int = Field(default=0, description="Year of publication (integer for range queries)")
    citation_count: int = Field(default=0, description="Number of citations (impact proxy)")
    study_type: str = Field(default="unknown", description="Normalized study type (meta_analysis, clinical_trial, etc.)")
    source_url: str = Field(default="", description="Direct URL to paper (DOI resolver or OpenAlex)")
    field_of_study: str = Field(default="", description="Primary field of study")

class PaperChunk(BaseModel):
    """A single chunk of a paper with its metadata — used for ingestion and retrieval."""
    paper_id: str
    title: str = ""
    authors: str = ""
    publication_year: int = 0
    citation_count: int = 0
    study_type: str = "unknown"
    chunk_text: str = ""
    chunk_index: int = 0
    source_url: str = ""
    field_of_study: str = ""

    def to_metadata_dict(self) -> dict:
        """Convert to a flat dict suitable for ChromaDB metadata storage."""
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "publication_year": self.publication_year,
            "citation_count": self.citation_count,
            "study_type": self.study_type,
            "chunk_index": self.chunk_index,
            "source_url": self.source_url,
            "field_of_study": self.field_of_study,
        }

    @classmethod
    def from_openalex_work(cls, work: dict, chunk_text: str, chunk_index: int = 0) -> "PaperChunk":
        """
        Factory method to create a PaperChunk from an OpenAlex work dict.
        """
        authors_list = []
        for authorship in work.get("authorships", [])[:5]:
            author = authorship.get("author", {})
            name = author.get("display_name", "")
            if name:
                authors_list.append(name)
        authors_str = ", ".join(authors_list)

        field = ""
        primary_topic = work.get("primary_topic") or {}
        if primary_topic:
            field = primary_topic.get("field", {}).get("display_name", "")

        work_type = work.get("type", "article")
        study_type = _normalize_study_type(work_type, work.get("title", ""))

        doi = work.get("doi", "")
        openalex_id = work.get("id", "")
        source_url = doi if doi else openalex_id

        return cls(
            paper_id=openalex_id,
            title=work.get("title", ""),
            authors=authors_str,
            publication_year=work.get("publication_year", 0) or 0,
            citation_count=work.get("cited_by_count", 0) or 0,
            study_type=study_type,
            chunk_text=chunk_text,
            chunk_index=chunk_index,
            source_url=source_url,
            field_of_study=field,
        )

def _normalize_study_type(work_type: str, title: str) -> str:
    """
    Heuristic normalization of study type from OpenAlex work type and title.
    """
    title_lower = title.lower() if title else ""

    if "meta-analysis" in title_lower or "meta analysis" in title_lower:
        return "meta_analysis"
    elif "systematic review" in title_lower:
        return "systematic_review"
    elif "randomized" in title_lower or "randomised" in title_lower or "rct" in title_lower:
        return "clinical_trial"
    elif "cohort" in title_lower or "observational" in title_lower or "cross-sectional" in title_lower:
        return "observational"
    elif "case report" in title_lower or "case study" in title_lower:
        return "case_report"
    elif "review" in title_lower:
        return "review"
    elif work_type == "article":
        return "article"
    else:
        return work_type or "unknown"
