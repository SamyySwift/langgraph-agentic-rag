from typing import Any, Dict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_tavily import TavilySearch

from graph.state import GraphState

load_dotenv()

tavily = TavilySearch(max_search=5)


def search(state: GraphState) -> Dict[str, Any]:
    print("---WEB SEARCH---")
    question = state["question"]
    documents = state.get("documents")

    tavily_results = tavily.invoke({"query": question})
    joined_result = "\n".join([res["content"] for res in tavily_results["results"]])

    # Convert tavily search content to langchain Documents
    tavily_documents = Document(page_content=joined_result)

    if documents is not None:
        documents.append(tavily_documents)
    else:
        documents = [tavily_documents]

    return {"documents": documents}
