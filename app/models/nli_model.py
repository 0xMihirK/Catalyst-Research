"""
NLI (Natural Language Inference) model loader.
Singleton pattern to avoid reloading the model on every call.
Used for post-generation citation verification.
"""

from __future__ import annotations
import logging
from typing import Optional

logger = logging.getLogger(__name__)

_nli_pipeline = None

def get_nli_pipeline():
    """
    Returns a cached HuggingFace text-classification pipeline
    for NLI (entailment / contradiction / neutral).
    Loads on first call, reuses thereafter.
    """
    global _nli_pipeline

    if _nli_pipeline is not None:
        return _nli_pipeline

    from app.config import NLI_MODEL, NLI_DEVICE

    logger.info(f"Loading NLI model: {NLI_MODEL} (device={NLI_DEVICE})")

    try:
        from transformers import pipeline as hf_pipeline

        _nli_pipeline = hf_pipeline(
            "text-classification",
            model=NLI_MODEL,
            device=NLI_DEVICE,
        )
        logger.info("NLI model loaded successfully.")
    except Exception as e:
        logger.warning(f"Failed to load NLI model: {e}. Verification will be skipped.")
        _nli_pipeline = None

    return _nli_pipeline

def classify_entailment(premise: str, hypothesis: str) -> Optional[dict]:
    """
    Classify whether the hypothesis is entailed by the premise.

    Returns:
        dict with 'label' (ENTAILMENT/CONTRADICTION/NEUTRAL) and 'score',
        or None if model is not available.
    """
    pipe = get_nli_pipeline()
    if pipe is None:
        return None

    try:
        result = pipe(
            {"text": premise, "text_pair": hypothesis},
            truncation=True,
            max_length=512,
        )
        return result if isinstance(result, dict) else result[0]
    except Exception as e:
        logger.error(f"NLI classification error: {e}")
        return None
