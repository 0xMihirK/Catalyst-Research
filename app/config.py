"""
Central configuration module.
Loads all settings from .env and provides typed access.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

_project_root = Path(__file__).resolve().parent.parent
load_dotenv(_project_root / ".env")

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_MODEL: str = os.getenv("GOOGLE_MODEL", "gemini-3.1-flash-lite-preview")

EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "google")

_raw_chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "chroma_db")
if not os.path.isabs(_raw_chroma_dir):
    CHROMA_PERSIST_DIR: str = str((_project_root / _raw_chroma_dir).resolve())
else:
    CHROMA_PERSIST_DIR: str = _raw_chroma_dir
    
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "scientific_papers")

OPENALEX_EMAIL: str = os.getenv("OPENALEX_EMAIL", "")

NLI_MODEL: str = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")
NLI_DEVICE: int = int(os.getenv("NLI_DEVICE", "-1"))

HYBRID_ALPHA: float = float(os.getenv("HYBRID_ALPHA", "0.6"))
RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "100"))
RERANKED_TOP_K: int = int(os.getenv("RERANKED_TOP_K", "20"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "768"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
