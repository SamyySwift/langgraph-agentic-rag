from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b")


class GradeDocuments(BaseModel):
    """Binary grade for relavance check on the retrieved documents"""

    binary_grade: str = Field(
        description="Use 'Yes' or 'no' to indicate whether or not retrieved Documents are relevant to the question"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)

system_prompt = """You're a grader assessing relevance of a retrieved document to a user question.\n
    If the document contains keywords or semantic meaning related to the question, grade it as relevant. Assign a binary\n
    score 'yes' or 'no' to indicate whether the document is relevant to the question"""


prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)


retrieval_grader = prompt_template | structured_llm_grader
