"""
LangGraph StateGraph definition and compilation.
Wires all nodes with sequential and conditional edges.
"""

import logging
from langgraph.graph import StateGraph, END

from app.graph.state import ResearchState
from app.graph.nodes.retriever import retriever_node
from app.graph.nodes.reranker import reranker_node
from app.graph.nodes.analyst import analyst_node
from app.graph.nodes.stance import stance_detection_node
from app.graph.nodes.synthesis import synthesis_node
from app.graph.nodes.verification import verification_node
from app.graph.nodes.editor import editor_node
from app.graph.routing import route_stance_or_synthesis, route_verification

logger = logging.getLogger(__name__)

def create_graph() -> StateGraph:
    """
    Build and return the compiled LangGraph StateGraph.

    Graph topology:
        [START]
           │
           ▼
        [retriever]          ← Hybrid BM25 + Dense search + OpenAlex live
           │
           ▼
        [reranker]           ← Citation/recency/methodology re-ranking
           │
           ▼
        [analyst]            ← Extract findings, map claims to paper IDs
           │
           ├─(binary?)─► [stance_detection] ← Multi-turn debate per paper
           │                    │
           │                    ▼
           └─(non-binary)─► [synthesis]      ← Draft markdown report with citations
                                │
                                ▼
                           [verification]    ← NLI-based fact-checking
                                │
                           (needs edit?)
                                ├─► [editor] ← Rewrite unsupported claims
                                │      │
                                └──────┴──► [END]
    """
    workflow = StateGraph(ResearchState)

    workflow.add_node("retriever", retriever_node)
    workflow.add_node("reranker", reranker_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("stance_detection", stance_detection_node)
    workflow.add_node("synthesis", synthesis_node)
    workflow.add_node("verification", verification_node)
    workflow.add_node("editor", editor_node)

    workflow.set_entry_point("retriever")

    workflow.add_edge("retriever", "reranker")
    workflow.add_edge("reranker", "analyst")

    workflow.add_conditional_edges(
        "analyst",
        route_stance_or_synthesis,
        {
            "stance": "stance_detection",
            "synthesis": "synthesis",
        }
    )

    workflow.add_edge("stance_detection", "synthesis")

    workflow.add_edge("synthesis", "verification")

    workflow.add_conditional_edges(
        "verification",
        route_verification,
        {
            "needs_edit": "editor",
            "clean": END,
        }
    )

    workflow.add_edge("editor", END)

    logger.info("LangGraph StateGraph created successfully")
    return workflow

def compile_graph():
    """Compile the graph with optional checkpointing."""
    workflow = create_graph()

    app = workflow.compile()
    logger.info("LangGraph compiled and ready")
    return app

_compiled_graph = None

def get_compiled_graph():
    """Get or create the compiled graph singleton."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = compile_graph()
    return _compiled_graph

async def run_research_pipeline(
    query: str,
    metadata_filters: dict = None,
) -> ResearchState:
    """
    Execute the full research pipeline.

    Args:
        query: User's research question
        metadata_filters: Optional filters (year_from, study_type, etc.)

    Returns:
        Final ResearchState with all outputs populated
    """
    app = get_compiled_graph()

    initial_state: ResearchState = {
        "user_query": query,
        "metadata_filters": metadata_filters or {},
        "retrieved_chunks": [],
        "top_papers": [],
        "structured_analysis": "",
        "paper_stance_map": {},
        "raw_synthesis": "",
        "verified_synthesis": "",
        "consensus_data": {},
        "verification_flags": [],
        "error": None,
    }

    logger.info(f"Starting research pipeline: '{query[:80]}...'")

    try:
        final_state = await app.ainvoke(initial_state)
        logger.info("Research pipeline completed successfully")

        if not final_state.get("verified_synthesis"):
            final_state["verified_synthesis"] = final_state.get("raw_synthesis", "")

        return final_state

    except Exception as e:
        logger.error(f"Pipeline execution error: {e}")
        initial_state["error"] = str(e)
        initial_state["verified_synthesis"] = f"**Pipeline Error:** {str(e)}"
        return initial_state

import asyncio
import threading

class AsyncRunner:
    """
    Maintains a dedicated background thread with a permanent asyncio event loop.
    This fully resolves grpc.aio and Streamlit Thread incompatibilities.
    """
    _loop = None
    _thread = None

    @classmethod
    def get_loop(cls):
        if cls._loop is None:
            cls._loop = asyncio.new_event_loop()
            def start_loop(loop):
                asyncio.set_event_loop(loop)
                loop.run_forever()
            cls._thread = threading.Thread(target=start_loop, args=(cls._loop,), daemon=True)
            cls._thread.start()
        return cls._loop

    @classmethod
    def run(cls, coro):
        future = asyncio.run_coroutine_threadsafe(coro, cls.get_loop())
        return future.result()

def run_research_pipeline_sync(
    query: str,
    metadata_filters: dict = None,
) -> ResearchState:
    """
    Execute the full research pipeline synchronously.
    
    This is heavily useful for Streamlit or thread-based runtimes 
    that struggle with asyncio loops. LangGraph will abstract the asyncio 
    execution entirely behind the scenes.
    """
    app = get_compiled_graph()

    initial_state: ResearchState = {
        "user_query": query,
        "metadata_filters": metadata_filters or {},
        "retrieved_chunks": [],
        "top_papers": [],
        "structured_analysis": "",
        "paper_stance_map": {},
        "raw_synthesis": "",
        "verified_synthesis": "",
        "consensus_data": {},
        "verification_flags": [],
        "error": None,
    }

    logger.info(f"Starting SYNC research pipeline via AsyncRunner: '{query[:80]}...'")

    try:
        final_state = AsyncRunner.run(app.ainvoke(initial_state))
        logger.info("Research pipeline completed successfully")

        if not final_state.get("verified_synthesis"):
            final_state["verified_synthesis"] = final_state.get("raw_synthesis", "")

        return final_state

    except Exception as e:
        logger.error(f"Pipeline execution error: {e}")
        initial_state["error"] = str(e)
        initial_state["verified_synthesis"] = f"**Pipeline Error:** {str(e)}"
        return initial_state
