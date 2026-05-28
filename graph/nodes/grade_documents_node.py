from graph.chains.retrieval_doc_grader import retrieval_grader
from graph.state import GraphState


def grade_document_node(state: GraphState):
    """
    Determines whether the retrived document are relevant to the question.
    If any document is not relevant, the search_web flag is set to True

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): the update state with filtered documents
    """
    print("Searching the web...")
    question = state["question"]
    docs = state["documents"]

    filtered_docs = []
    web_search = False
    for doc in docs:
        grade = retrieval_grader.invoke(
            {"question": question, "document": doc.page_content}
        )
        if grade.binary_grade.lower() == "yes":
            filtered_docs.append(doc)
        else:
            web_search = True
    
    return {"documents": filtered_docs, "search_web": web_search}
