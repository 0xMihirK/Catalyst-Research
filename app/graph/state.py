"""
LangGraph state definitions.
ResearchState is the typed shared state that flows between all graph nodes.
"""

from typing import TypedDict, Optional

class PaperChunkState(TypedDict):
    """A single paper chunk in the graph state."""
    paper_id: str
    title: str
    authors: str
    publication_year: int
    citation_count: int
    study_type: str
    chunk_text: str
    source_url: str
    field_of_study: str

class ResearchState(TypedDict):
    """
    Typed state object shared across all LangGraph nodes.

    Flow: retriever → reranker → analyst → [stance_detection] → synthesis → verification → [editor] → END
    """
    user_query: str
    metadata_filters: dict

    retrieved_chunks: list[PaperChunkState]
    top_papers: list[PaperChunkState]

    structured_analysis: str
    paper_stance_map: dict

    raw_synthesis: str
    verified_synthesis: str
    consensus_data: dict

    verification_flags: list[str]
    error: Optional[str]
