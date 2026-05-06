"""
Embedding model factory.
Returns a LangChain Embeddings-compatible object based on environment config.
"""

from langchain_core.embeddings import Embeddings

def get_embedding_model(provider: str = None) -> Embeddings:
    """
    Factory function returning a LangChain-compatible embedding model.

    Args:
        provider: Override for EMBEDDING_PROVIDER env var.
                  Options: 'nomic', 'qwen3', 'huggingface'

    Returns:
        LangChain Embeddings instance
    """
    if provider is None:
        from app.config import EMBEDDING_PROVIDER
        provider = EMBEDDING_PROVIDER

    provider = provider.lower()

    if provider == "nomic":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="nomic-ai/nomic-embed-text-v1.5",
            model_kwargs={"trust_remote_code": True, "device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    elif provider == "qwen3":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="Qwen/Qwen3-Embedding",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        
    elif provider == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from app.config import GOOGLE_API_KEY
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", 
            google_api_key=GOOGLE_API_KEY
        )

    else:
        raise ValueError(
            f"Unknown embedding provider: '{provider}'. "
            f"Supported: google, nomic, qwen3, huggingface"
        )
