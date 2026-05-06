"""
Stance Detection Node — Multi-turn adversarial debate (COLA framework).
For binary questions, debates each paper's stance via Yes/No advocates + decision maker.
"""

import asyncio
import json
import logging

from langchain_core.prompts import ChatPromptTemplate

from app.graph.state import ResearchState
from app.models.llm_factory import get_llm

logger = logging.getLogger(__name__)

DEBATE_PROMPT_YES = ChatPromptTemplate.from_messages([
    ("system", """You are a scientific advocate arguing that the following abstract SUPPORTS the hypothesis: '{hypothesis}'.
Cite specific p-values, effect sizes, and conclusions from the abstract to make your case.
Do not fabricate any data or statistics. Only use information present in the abstract.
Be concise but thorough."""),
    ("human", "Abstract:\n{abstract}")
])

DEBATE_PROMPT_NO = ChatPromptTemplate.from_messages([
    ("system", """You are a scientific advocate arguing that the following abstract DOES NOT SUPPORT or CONTRADICTS the hypothesis: '{hypothesis}'.
Cite specific limitations, null findings, or contradictory data from the abstract.
Do not fabricate any data or statistics. Only use information present in the abstract.
Be concise but thorough."""),
    ("human", "Abstract:\n{abstract}")
])

DECISION_MAKER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a scientific decision-maker. Review both advocate arguments and assign a final stance classification.
Output ONLY a valid JSON object with this exact format:
{{"stance": "yes" or "no" or "possibly" or "mixed", "confidence": 0.0 to 1.0, "rationale": "brief reason"}}
Base your decision strictly on the arguments provided. Do not fabricate."""),
    ("human", "Hypothesis: {hypothesis}\n\nYES argument:\n{yes_arg}\n\nNO argument:\n{no_arg}")
])

async def _debate_single_paper(
    paper: dict,
    hypothesis: str,
    llm,
    semaphore: asyncio.Semaphore,
) -> tuple[str, dict]:
    """Run the full Yes/No/Decision debate for a single paper, concurrently."""
    paper_id = paper.get("paper_id", "unknown")
    abstract = paper.get("chunk_text", "")

    if not abstract or len(abstract) < 50:
        return paper_id, {"stance": "mixed", "confidence": 0.0, "rationale": "Insufficient abstract"}

    async with semaphore:
        try:
            yes_chain = DEBATE_PROMPT_YES | llm
            no_chain = DEBATE_PROMPT_NO | llm

            yes_result, no_result = await asyncio.gather(
                yes_chain.ainvoke({"hypothesis": hypothesis, "abstract": abstract}),
                no_chain.ainvoke({"hypothesis": hypothesis, "abstract": abstract}),
            )

            content_yes = yes_result.content if hasattr(yes_result, "content") else str(yes_result)
            if isinstance(content_yes, list):
                content_yes = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content_yes])
            yes_arg = content_yes

            content_no = no_result.content if hasattr(no_result, "content") else str(no_result)
            if isinstance(content_no, list):
                content_no = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content_no])
            no_arg = content_no

            decision_chain = DECISION_MAKER_PROMPT | llm
            decision_result = await decision_chain.ainvoke({
                "hypothesis": hypothesis,
                "yes_arg": yes_arg,
                "no_arg": no_arg,
            })

            content_decision = decision_result.content if hasattr(decision_result, "content") else str(decision_result)
            if isinstance(content_decision, list):
                content_decision = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content_decision])
            decision_text = content_decision

            try:
                decision_text = decision_text.strip()
                if decision_text.startswith("```"):
                    decision_text = decision_text.split("```")[1]
                    if decision_text.startswith("json"):
                        decision_text = decision_text[4:]
                decision = json.loads(decision_text.strip())
            except json.JSONDecodeError:
                decision = {"stance": "mixed", "confidence": 0.5, "rationale": "Parse error"}

            valid_stances = {"yes", "no", "possibly", "mixed"}
            stance_val = decision.get("stance", "mixed").lower()
            if stance_val not in valid_stances:
                stance_val = "mixed"
            decision["stance"] = stance_val

            logger.debug(f"Paper {paper_id[:30]}: stance={stance_val}")
            return paper_id, decision

        except Exception as e:
            logger.error(f"Stance detection failed for {paper_id}: {e}")
            return paper_id, {"stance": "mixed", "confidence": 0.0, "rationale": f"Error: {str(e)[:50]}"}

async def stance_detection_node(state: ResearchState) -> dict:
    """
    Multi-turn adversarial debate for each paper to determine stance.
    All papers are debated concurrently for maximum throughput.
    Aggregates into consensus percentages.
    """
    top_papers = state.get("top_papers", [])
    hypothesis = state["user_query"]

    if not top_papers:
        logger.warning("Stance detection: no papers to analyze")
        return {"paper_stance_map": {}, "consensus_data": {}}

    temp = state.get("metadata_filters", {}).get("llm_temperature", 0.2)
    llm = get_llm(temperature=temp)

    papers_to_debate = top_papers[:10]
    logger.info(f"Running parallel stance detection on {len(papers_to_debate)} papers")

    semaphore = asyncio.Semaphore(5)

    tasks = [
        _debate_single_paper(paper, hypothesis, llm, semaphore)
        for paper in papers_to_debate
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    stance_map = {}
    for result in results:
        if isinstance(result, Exception):
            logger.error(f"Debate task exception: {result}")
            continue
        paper_id, decision = result
        stance_map[paper_id] = decision

    counts = {"yes": 0, "no": 0, "possibly": 0, "mixed": 0}
    for v in stance_map.values():
        stance = v.get("stance", "mixed")
        counts[stance] = counts.get(stance, 0) + 1

    total = sum(counts.values()) or 1
    consensus_data = {k: round(v / total * 100, 1) for k, v in counts.items()}

    logger.info(f"Stance detection complete. Consensus: {consensus_data}")

    return {
        "paper_stance_map": stance_map,
        "consensus_data": consensus_data,
    }
