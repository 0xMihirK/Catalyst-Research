"""
LLM factory — returns a LangChain BaseChatModel based on environment config.
Supports Google Gemini API.
"""

from langchain_core.language_models import BaseChatModel

def get_llm(temperature: float = 0.1) -> BaseChatModel:
    """
    Factory function returning a LangChain-compatible chat model.
    Provider is determined by LLM_PROVIDER env var.
    """
    from app.config import (
        LLM_PROVIDER,
        GOOGLE_API_KEY, GOOGLE_MODEL,
    )

    provider = LLM_PROVIDER.lower()

    if provider == "gemini" or provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=GOOGLE_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=temperature,
        )

    else:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Supported: gemini"
        )
