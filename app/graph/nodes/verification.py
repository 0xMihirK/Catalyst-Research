"""
Verification Node — NLI-based post-generation citation verification.
Checks each cited sentence against its source chunk for entailment.
Flags contradictions and unsupported claims.
"""

import logging
import re
from app.graph.state import ResearchState
from app.models.nli_model import classify_entailment

logger = logging.getLogger(__name__)

def _parse_citations(text: str) -> list[tuple[str, str]]:
    """
    Extract (sentence, paper_id) pairs from synthesized markdown.
    Splits text into full sentences to ensure the NLI model receives proper context,
    rather than splitting mid-sentence on multiple citations.
    """
    if not text:
        return []

    sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
    pairs = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        brackets = re.findall(r'\[([^\]]+)\]', sentence)
        for b in brackets:
            paper_id = b
            
            clean_sentence = re.sub(r'[*#_`]', '', sentence)
            pairs.append((clean_sentence, paper_id))
            
    return pairs

async def verification_node(state: ResearchState) -> dict:
    """
    For each cited sentence in the synthesis:
    1. Find the source chunk by paper_id
    2. Run NLI to classify: Entailment | Contradiction | Neutral
    3. Flag Contradiction and Neutral sentences
    """
    synthesis = state.get("raw_synthesis", "")
    top_papers = state.get("top_papers", [])

    if not synthesis:
        logger.warning("Verification: no synthesis to verify")
        return {"verification_flags": []}

    citation_pairs = _parse_citations(synthesis)
    if not citation_pairs:
        logger.info("No citations found to verify")
        return {"verification_flags": [], "verified_synthesis": synthesis}

    logger.info(f"Verification: checking {len(citation_pairs)} cited sentences")

    source_texts = {p["paper_id"]: p["chunk_text"] for p in top_papers}
    for p in top_papers:
        pid = p["paper_id"]
        if "/" in pid:
            short_id = pid.split("/")[-1]
            source_texts[short_id] = p["chunk_text"]
    
    flags = []
    verified_count = 0
    skipped_count = 0

    for sentence, pid in citation_pairs:
        source_text = source_texts.get(pid)
        
        if not source_text:
            flags.append(f"MISSING_SOURCE: \"{sentence[:50]}...\" [cited: {pid}]")
            continue

        result = classify_entailment(premise=source_text, hypothesis=sentence)
        if result is None:
            skipped_count += 1
            continue

        label = result["label"].upper()
        score = result["score"]

        if "CONTRADICTION" in label:
            flags.append(f"CONTRADICTION (conf={score:.2f}): \"{sentence[:50]}...\" [source: {pid}]")
        elif "NEUTRAL" in label:
            if score > 0.6: 
                flags.append(f"WEAK_SUPPORT (conf={score:.2f}): \"{sentence[:50]}...\" [source: {pid}]")
        else:
            verified_count += 1

    logger.info(f"Verification complete: {verified_count} verified, {len(flags)} flagged, {skipped_count} skipped (NLI unavailable)")

    return {
        "verification_flags": flags,
        "verified_synthesis": synthesis
    }
