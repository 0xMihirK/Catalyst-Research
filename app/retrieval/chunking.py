"""
Text chunking strategies for scientific documents.
Abstracts are kept whole; full-text PDFs are split with overlap.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_abstract_splitter() -> None:
    """
    Abstracts are embedded as a single chunk — no splitting needed.
    This function exists for API symmetry.
    """
    return None

def get_fulltext_splitter() -> RecursiveCharacterTextSplitter:
    """
    Splitter for full-text PDF content.
    Uses scientific-aware separators with ~13% overlap.
    """
    import os
    from app.config import CHUNK_OVERLAP
    chunk_size = int(os.getenv("CHUNK_SIZE", "768"))
    
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

def get_precision_splitter() -> RecursiveCharacterTextSplitter:
    """
    Smaller chunks for precision matching (specific methodologies,
    chemical compounds, genetic markers).
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=256,
        chunk_overlap=30,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

def chunk_abstract(abstract_text: str) -> list[str]:
    """
    Chunk an abstract. Abstracts are kept whole to preserve
    the complete narrative arc from methodology to findings.
    """
    if not abstract_text or len(abstract_text.strip()) < 10:
        return []
    return [abstract_text.strip()]

def chunk_fulltext(full_text: str) -> list[str]:
    """
    Chunk a full-text document into overlapping segments
    optimized for scientific prose.
    """
    if not full_text or len(full_text.strip()) < 50:
        return []
    splitter = get_fulltext_splitter()
    return splitter.split_text(full_text)

def chunk_for_precision(text: str) -> list[str]:
    """
    Create smaller chunks for precise factual lookups
    (specific compounds, gene names, statistics).
    """
    if not text or len(text.strip()) < 20:
        return []
    splitter = get_precision_splitter()
    return splitter.split_text(text)
