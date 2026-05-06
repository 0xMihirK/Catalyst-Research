"""
Chat API endpoint — POST /api/chat
Single-document conversational RAG for deep-diving into one paper.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate

from app.models.llm_factory import get_llm
from app.retrieval.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)
router = APIRouter()

class ChatRequest(BaseModel):
    """Request body for single-document chat."""
    question: str = Field(..., description="Question about a specific paper")
    paper_id: str = Field(..., description="Paper ID to scope the conversation to")
    chat_history: list[dict] = Field(default=[], description="Previous messages [{role, content}]")

class ChatResponse(BaseModel):
    """Response from the chat endpoint."""
    answer: str
    sources: list[str]
    paper_id: str

CHAT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful scientific research assistant. You are answering questions
about a specific academic paper. Use ONLY the provided context to answer.

RULES:
1. Answer based ONLY on the provided context from this paper.
2. If the context doesn't contain enough information, say so explicitly.
3. Cite specific parts of the context in your answer.
4. Be precise and scientific in your language.
5. Never use your internal knowledge for factual claims."""),
    ("human", """Context from the paper:
{context}

Question: {question}

Previous conversation:
{chat_history}

Answer the question based only on the context above."""),
])

@router.post("/chat", response_model=ChatResponse)
async def chat_with_paper(request: ChatRequest):
    """
    Conversational Q&A scoped to a single paper's content.
    Retrieves relevant chunks from the paper and generates answers.
    """
    logger.info(f"Chat request: paper={request.paper_id[:30]}, q='{request.question[:60]}'")

    try:
        vectorstore = get_vectorstore()
        where_filter = {"paper_id": {"$eq": request.paper_id}}

        docs = vectorstore.similarity_search(
            request.question,
            k=5,
            filter=where_filter,
        )

        if not docs:
            docs = vectorstore.similarity_search(request.question, k=5)
            docs = [d for d in docs if request.paper_id in d.metadata.get("paper_id", "")]

        if not docs:
            return ChatResponse(
                answer="No content found for this paper in the database. Please ensure the paper has been ingested.",
                sources=[],
                paper_id=request.paper_id,
            )

        context = "\n\n---\n\n".join(doc.page_content for doc in docs)

        history_str = ""
        for msg in request.chat_history[-6:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"

        llm = get_llm(temperature=0.1)
        chain = CHAT_PROMPT | llm

        result = await chain.ainvoke({
            "context": context,
            "question": request.question,
            "chat_history": history_str or "None",
        })

        answer = result.content if hasattr(result, "content") else str(result)
        sources = list(set(
            doc.metadata.get("title", "Unknown") for doc in docs
        ))

        return ChatResponse(
            answer=answer,
            sources=sources,
            paper_id=request.paper_id,
        )

    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
