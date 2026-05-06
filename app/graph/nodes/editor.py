"""
Editor Node — Post-verification editor.
Rewrites or removes sentences flagged by the verification node.
"""

import logging
from langchain_core.prompts import ChatPromptTemplate
from app.graph.state import ResearchState
from app.models.llm_factory import get_llm

logger = logging.getLogger(__name__)

EDITOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a scientific editor. You will receive a synthesis and a list of flagged sentences
that are NOT sufficiently supported by their cited sources.

For each flagged sentence:
- If it can be rewritten more cautiously to align with the source, rewrite it with hedging language (e.g., "may", "suggests", "preliminary evidence indicates").
- If it cannot be supported at all, replace it with: "[INSUFFICIENT EVIDENCE: claim removed]"
- Do NOT add any new claims or citations.
- Do NOT modify sentences that are NOT flagged.

Output the complete revised synthesis in markdown format."""),
    ("human", """Original synthesis:
{synthesis}

Flagged sentences:
{flags}

Produce the revised synthesis now.""")
])

async def editor_node(state: ResearchState) -> dict:
    """
    Revise the synthesis by rewriting or removing unsupported claims.
    Only runs if verification_flags is non-empty.
    """
    synthesis = state.get("raw_synthesis", "")
    flags = state.get("verification_flags", [])

    if not synthesis:
        logger.warning("Editor: no synthesis to edit")
        return {"verified_synthesis": ""}

    if not flags:
        logger.info("Editor: no flags, passing synthesis through unchanged")
        return {"verified_synthesis": synthesis}

    logger.info(f"Editor: processing {len(flags)} flags...")

    try:
        temp = state.get("metadata_filters", {}).get("llm_temperature", 0.1)
        llm = get_llm(temperature=temp)
        chain = EDITOR_PROMPT | llm

        result = await chain.ainvoke({
            "synthesis": synthesis,
            "flags": "\n".join([f"- {f}" for f in flags])
        })

        content = result.content if hasattr(result, "content") else str(result)
        if isinstance(content, list):
            content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
        edited_text = content
        
        warning_block = "\n\n---\n\n⚠️ **Verification Warnings:**\n" + "\n".join([f"- {f}" for f in flags])
        verified_synthesis = edited_text + warning_block
        
        logger.info(f"Editor: revised synthesis ({len(flags)} flags addressed)")
        return {"verified_synthesis": verified_synthesis}

    except Exception as e:
        logger.error(f"Editor node error: {e}")
        return {"verified_synthesis": synthesis, "error": str(e)}
