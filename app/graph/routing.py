"""
Conditional edge routing functions for the LangGraph StateGraph.
Determines dynamic flow between nodes based on intermediate state.
"""

import logging
from app.graph.state import ResearchState

logger = logging.getLogger(__name__)

def route_stance_or_synthesis(state: ResearchState) -> str:
    """
    After the analyst node, determine whether to run stance detection
    or skip directly to synthesis.

    Stance detection is triggered for binary/polarized questions
    (yes/no, does X cause Y, is X effective, etc.)
    """
    query = state.get("user_query", "").lower().strip()

    binary_indicators = [
        "does ", "do ", "is ", "are ", "can ", "will ", "should ",
        "has ", "have ", "could ", "would ",
        "effective", "cause", "cure", "prevent", "treat",
        "safe", "harmful", "beneficial", "associated with",
        "increase", "decrease", "improve", "reduce",
        "yes or no", "true or false",
    ]

    is_binary = any(
        query.startswith(ind) or f" {ind}" in query
        for ind in binary_indicators
    )

    if "?" in query and is_binary:
        logger.info(f"Routing: binary question detected → stance_detection")
        return "stance"

    if is_binary:
        logger.info(f"Routing: possible binary question → stance_detection")
        return "stance"

    logger.info(f"Routing: non-binary query → synthesis (skipping stance)")
    return "synthesis"

def route_verification(state: ResearchState) -> str:
    """
    After the verification node, determine whether to run the editor
    or finish directly.

    Editor is triggered only if there are flagged sentences.
    """
    flags = state.get("verification_flags", [])

    if flags:
        logger.info(f"Routing: {len(flags)} verification flags → editor")
        return "needs_edit"
    else:
        logger.info("Routing: no verification flags → clean (END)")
        return "clean"
