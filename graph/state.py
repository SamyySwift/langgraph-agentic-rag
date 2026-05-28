from typing import List, TypedDict


class GraphState(TypedDict):
    """
    Represents the state of the graph

    Attributes:
        question: question
        generation: LLM generation
        search_web: whether to add search
        documents: list of douments

    """

    question: str
    generation: str
    search_web: bool
    documents: List[str]
