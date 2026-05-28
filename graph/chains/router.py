from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from dotenv import load_dotenv


load_dotenv()


llm = ChatGroq(model="openai/gpt-oss-20b")

class RouteQuery(BaseModel):
    """Routes a user quesry to the most relevant datasource"""

    datasource: Literal["vectorstore", "websearch"] = Field(..., description="Given a user question choose to route it to websearch or vectorstore")


structured_llm_router = llm.with_structured_output(RouteQuery) 

system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""


route_prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "{question}")

])

question_router = route_prompt | structured_llm_router