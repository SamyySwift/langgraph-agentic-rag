from graph.chains.router import RouteQuery
from graph.chains.answer_grader import GradeAnswer, answer_grader
from graph.chains.hallucination_grader import GradeHallucinations, hallucination_grader
from graph.chains.generation_chain import generation_chain
from graph.chains.router import question_router
from dotenv import load_dotenv

from graph.chains.retrieval_doc_grader import GradeDocuments, retrieval_grader
from ingestion_pipeline import retriever

load_dotenv()


def test_retrival_garder_answer_yes() -> None:
    question = "prompt engineering"
    retrived_docs = retriever.invoke(question)
    doc_content = retrived_docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_content}
    )

    assert res.binary_grade.lower() == "yes"


def test_retrival_garder_answer_no() -> None:
    question = "How to make a car"
    retrived_docs = retriever.invoke(question)
    doc_content = retrived_docs[0].page_content

    res: GradeDocuments = retrieval_grader.invoke(
        {"question": question, "document": doc_content}
    )

    assert res.binary_grade.lower() == "no"



def test_hallucination_answer_yes() -> None:
    question = "agent memory"
    retrived_docs = retriever.invoke(question)

    generation = generation_chain.invoke(
        {"question": question, "context": retrived_docs}
    )

    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": retrived_docs, "generation": generation}
    )

    assert res.binary_score


def test_answer_grader_yes() -> None:
    question = "agent memory"
    retrived_docs = retriever.invoke(question)

    generation = generation_chain.invoke(
        {"question": question, "context": retrived_docs}
    )

    res: GradeAnswer = answer_grader.invoke(
        {"question": question, "generation": generation}
    )

    assert res.binary_score


def test_router_to_vectostore() -> None:
    question = "agent memory"

    res: RouteQuery = question_router.invoke(
        {"question": question}
    )

    assert res.datasource == "vectorstore"



def test_router_to_websearch() -> None:
    question = "Data Science"

    res: RouteQuery = question_router.invoke(
        {"question": question}
    )

    assert res.datasource == "websearch"