from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from graph.consts import GENERATE, GRADE_DOCUMENTS, RETRIEVE, WEBSEARCH
from graph.chains.hallucination_grader import hallucination_grader
from graph.chains.answer_grader import answer_grader
from graph.chains.router import question_router, RouteQuery
from graph.nodes import generate, grade_document_node, retrieve, search
from graph.state import GraphState

load_dotenv()


def route_question(state:GraphState) -> str:
    print("Determining best route")
    question = state["question"]

    res: RouteQuery = question_router.invoke({"question": question})
    if res.datasource == "websearch":
        print("---ROUTE QUESTION TO WEB SEARCH---")
        return WEBSEARCH
    print("---ROUTE QUESTION TO RAG---")
    return RETRIEVE

def decide_to_generate(state: GraphState):
    if state["search_web"]:
        return WEBSEARCH
    return GENERATE

def is_generation_grounded_in_documents(state: GraphState) -> str:
    docs = state["documents"]
    question = state["question"]
    generation = state["generation"]

    grade = hallucination_grader.invoke({"documents":docs, "generation":generation})

    if hallucination_grade := grade.binary_score:
        print("Generation is grounded in documents")
        print("Checking if generation answers the question")
        score = answer_grader.invoke({"question": question, "generation":generation})
        if answer_grade := score.binary_score:
            print("Answer resolves the question")
            return "useful"
        else:
            print("Generation does not address the question.")
            return "not_useful"
    else:
        print("Answer is not grounded in the document")
        return "not supported"


graph = StateGraph(GraphState)
graph.add_node(RETRIEVE, retrieve)
graph.add_node(GRADE_DOCUMENTS, grade_document_node)
graph.add_node(WEBSEARCH, search)
graph.add_node(GENERATE, generate)


graph.set_conditional_entry_point(route_question, {
    WEBSEARCH:WEBSEARCH,
    RETRIEVE: RETRIEVE
})
graph.add_edge(RETRIEVE, GRADE_DOCUMENTS)
graph.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {WEBSEARCH: WEBSEARCH, GENERATE: GENERATE},
)

graph.add_conditional_edges(GENERATE, is_generation_grounded_in_documents, {
    "useful": END,
    "not_useful": WEBSEARCH,
    "not supported": GENERATE
})

graph.add_edge(WEBSEARCH, GENERATE)
graph.add_edge(GENERATE, END)

app = graph.compile()

app.get_graph().draw_mermaid_png(output_file_path="flow.png")
