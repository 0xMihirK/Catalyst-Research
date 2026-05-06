"""
Analyst Node — Research Analyst.
Critically evaluates abstracts, extracts findings, and maps claims to paper IDs.
Outputs structured JSON analysis.
"""

import json
import logging

from langchain_core.prompts import ChatPromptTemplate

from app.graph.state import ResearchState
from app.models.llm_factory import get_llm

logger = logging.getLogger(__name__)

ANALYST_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a meticulous scientific analyst. You receive a list of paper abstracts and a research question.

Your task:
1. For each paper, identify: the primary finding, the methodology, key statistics (p-values, effect sizes, confidence intervals), and any stated limitations.
2. Explicitly map each factual claim to its paper_id using format: "claim" → "paper_id".
3. Identify patterns: where papers agree, where they conflict, and what the weight of evidence suggests.
4. Output ONLY valid JSON. Do NOT generate narrative prose.
5. Do NOT introduce any information not present in the provided abstracts.
6. NEVER fabricate statistics, paper IDs, or findings.

Output JSON format:
{{
    "papers_analyzed": [
        {{
            "paper_id": "...",
            "title": "...",
            "primary_finding": "...",
            "methodology": "...",
            "key_statistics": "...",
            "limitations": "...",
            "relevance_to_query": "high|medium|low"
        }}
    ],
    "patterns": {{
        "agreements": ["..."],
        "conflicts": ["..."],
        "evidence_weight": "strong|moderate|weak|insufficient"
    }},
    "claim_to_paper_map": [
        {{"claim": "...", "paper_id": "...", "confidence": "high|medium|low"}}
    ]
}}"""),
    ("human", "Research Question: {query}\n\nPapers:\n{papers_json}")
])

def _format_papers_for_analysis(papers: list[dict]) -> str:
    """Format top papers into a readable JSON string for the analyst prompt.
    
    Dynamically allocates context per paper based on total budget
    instead of hard-truncating at 2000 chars.
    """
    total_budget = 120_000
    n_papers = len(papers) if papers else 1
    per_paper_budget = total_budget // n_papers

    formatted = []
    for i, paper in enumerate(papers, 1):
        text = paper.get("chunk_text", "")
        formatted.append({
            "index": i,
            "paper_id": paper.get("paper_id", f"paper_{i}"),
            "title": paper.get("title", "Untitled"),
            "authors": paper.get("authors", "Unknown"),
            "year": paper.get("publication_year", 0),
            "citations": paper.get("citation_count", 0),
            "study_type": paper.get("study_type", "unknown"),
            "content": text[:per_paper_budget],
        })
    return json.dumps(formatted, indent=2)

async def analyst_node(state: ResearchState) -> dict:
    """
    Analyze top papers and produce structured JSON analysis
    with claim-to-paper mapping.
    """
    top_papers = state.get("top_papers", [])

    if not top_papers:
        logger.warning("Analyst: no papers to analyze")
        return {"structured_analysis": json.dumps({"error": "No papers available for analysis"})}

    papers_json = _format_papers_for_analysis(top_papers)

    try:
        temp = state.get("metadata_filters", {}).get("llm_temperature", 0.1)
        llm = get_llm(temperature=temp)
        chain = ANALYST_PROMPT | llm

        result = await chain.ainvoke({
            "query": state["user_query"],
            "papers_json": papers_json,
        })

        content = result.content if hasattr(result, "content") else str(result)
        if isinstance(content, list):
            content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
        analysis_text = content

        try:
            json.loads(analysis_text)
        except json.JSONDecodeError:
            analysis_text = json.dumps({
                "raw_analysis": analysis_text,
                "papers_analyzed": [],
                "patterns": {"agreements": [], "conflicts": [], "evidence_weight": "unknown"},
                "claim_to_paper_map": [],
            })

        logger.info(f"Analyst node completed analysis of {len(top_papers)} papers")
        return {"structured_analysis": analysis_text}

    except Exception as e:
        logger.error(f"Analyst node error: {e}")
        return {"structured_analysis": json.dumps({"error": str(e)}), "error": str(e)}
