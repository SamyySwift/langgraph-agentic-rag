from typing import Any, Dict

from graph.chains.generation_chain import generation_chain
from graph.state import GraphState


def generate(state: GraphState) -> Dict[str, Any]:
    question = state["question"]
    documents = state["documents"]

    response = generation_chain.invoke({"context": documents, "question": question})

    return {"generation": response}
