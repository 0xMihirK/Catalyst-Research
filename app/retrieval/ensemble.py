from typing import List
from langchain_core.documents import Document
from pydantic import ConfigDict
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.retrievers import BaseRetriever

class EnsembleRetriever(BaseRetriever):
    """
    Combines results from multiple retrievers using Reciprocal Rank Fusion (RRF).
    This is a standalone implementation to avoid Langchain __init__.py dependency bugs.
    """
    retrievers: List[BaseRetriever]
    weights: List[float]
    c: int = 60

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        rrf_score = {}
        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs, start=1):
                score = weight / (rank + self.c)
                key = (doc.page_content, doc.metadata.get("id", ""))
                
                if key not in rrf_score:
                    rrf_score[key] = {"doc": doc, "score": 0.0}
                rrf_score[key]["score"] += score
                
        sorted_results = sorted(list(rrf_score.values()), key=lambda x: x["score"], reverse=True)
        
        k = getattr(self.retrievers[0], "k", 4)
        
        return [res["doc"] for res in sorted_results][:k]
