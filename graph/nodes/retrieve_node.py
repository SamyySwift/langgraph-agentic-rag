from typing import Any, Dict

from graph.state import GraphState
from ingestion_pipeline import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("Retriving relevant documents...")

    question = state["question"]

    retrieved_docs = retriever.invoke(question)

    return {"documents": retrieved_docs}
