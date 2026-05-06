"""
Synthesis Node — Academic Author and Scientific Synthesizer.
Drafts a cohesive summary with inline citations, strictly grounded in the analyst output.
"""

import logging

from langchain_core.prompts import ChatPromptTemplate

from app.graph.state import ResearchState
from app.models.llm_factory import get_llm

logger = logging.getLogger(__name__)

SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert science communicator and academic researcher.
Your task is to write a highly detailed, comprehensive, and beautifully formatted scientific synthesis based ONLY on the structured analysis provided.

STRICT RULES & FORMATTING:
1. Every factual claim, statistic, or qualitative finding MUST end with a [paper_id] citation bracket inline with the sentence.
2. Provide deep, nuanced explanations. Do not just list findings; synthesize how they connect, contrast, or build upon each other. Ensure the document reads like a comprehensive review article.
3. Thematically group findings: Rather than summarizing paper by paper, organize the synthesis by scientific themes, mechanisms, or outcomes. Use descriptive sub-headers (
4. Use rich markdown formatting to make the document beautiful and highly scannable:
   - Use `>` blockquotes for "Executive Insights" — high-level takeaways that summarize the most critical breakthroughs or scientific consensus.
   - Use **bold text** to emphasize key terms, molecular pathways, variables, or major outcomes.
   - Use bullet points (`*` or `-`) with clear sub-bullets to organize distinct studies, methodologies, or thematic findings.
5. Structure the report beautifully with these specific headers:
6. If the evidence is insufficient to answer the query, state this explicitly at the beginning.
7. Never fabricate citations. Never use your internal knowledge.
8. Only use paper_ids that appear in the provided analysis.
9. If consensus data is available, integrate it smoothly into the text."""),
    ("human", """Research Query: {query}

Structured Analysis:
{analysis}

Consensus Data (if available): {consensus}

Write the synthesis now. Remember: EVERY claim must cite its source [paper_id].""")
])

async def synthesis_node(state: ResearchState) -> dict:
    """
    Draft a markdown report with inline citations.
    Every claim is traced back to a specific paper_id.
    """
    query = state["user_query"]
    analysis = state.get("structured_analysis", "")
    consensus = state.get("consensus_data", {})

    if not analysis:
        logger.warning("Synthesis: no analysis available")
        return {"raw_synthesis": "**Error:** No analysis was produced. The retrieval may have returned no results."}

    try:
        temp = state.get("metadata_filters", {}).get("llm_temperature", 0.2)
        llm = get_llm(temperature=temp)
        chain = SYNTHESIS_PROMPT | llm

        result = await chain.ainvoke({
            "query": query,
            "analysis": analysis,
            "consensus": str(consensus) if consensus else "Not available",
        })

        content = result.content if hasattr(result, "content") else str(result)
        if isinstance(content, list):
            content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
        synthesis_text = content
        logger.info(f"Synthesis node produced {len(synthesis_text)} characters")

        return {"raw_synthesis": synthesis_text}

    except Exception as e:
        logger.error(f"Synthesis node error: {e}")
        return {
            "raw_synthesis": f"**Synthesis Error:** {str(e)}",
            "error": str(e),
        }
