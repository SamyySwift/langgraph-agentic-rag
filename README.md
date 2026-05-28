# LangGraph Agentic RAG Workflow

This repository implements a state-of-the-art **Agentic/Adaptive RAG (Retrieval-Augmented Generation)** workflow using **LangGraph** and **LangChain**.

By combining local vector search with fallback web search and multi-step LLM-based grading, the system ensures that responses are highly relevant, factually grounded (minimizing hallucinations), and address the user's prompt directly.

---

## 🏗️ Architecture Overview

The system operates as a stateful graph that dynamically routes and evaluates information. Below is the decision-making loop:

```mermaid
graph TD
    Start([Start]) --> Route{Question Router}
    
    Route -- Vectorstore --> Retrieve[Retrieve Docs]
    Route -- Web Search --> WebSearch[Web Search]
    
    Retrieve --> GradeDocs{Grade Documents}
    
    GradeDocs -- All Relevant --> Generate[Generate Answer]
    GradeDocs -- Irrelevant Found --> WebSearch
    
    WebSearch --> Generate
    
    Generate --> HallucinationCheck{Hallucination Grader}
    
    HallucinationCheck -- Not Grounded --> Generate
    HallucinationCheck -- Grounded --> AnswerCheck{Answer Grader}
    
    AnswerCheck -- Useful / Solved --> End([End])
    AnswerCheck -- Not Useful --> WebSearch
```

*(You can also see the visual flow in [flow.png](flow.png))*

### Key Components

1. **Question Router**: Analyzes the query using `ChatGroq` (`openai/gpt-oss-20b`) to decide whether it should go to the local Vector Store (for questions on AI agents, prompt engineering, and adversarial attacks) or directly to a Web Search.
2. **Retriever**: Queries a Chroma DB to retrieve relevant document chunks from indexed articles.
3. **Document Grader**: Evaluates each retrieved document. If any documents are deemed irrelevant, it triggers a fallback Web Search to fetch supplemental context.
4. **Web Search (Tavily)**: Interacts with the Tavily Search API to gather real-time web results for queries not covered by local docs.
5. **Generator**: Produces the final natural language answer using a RAG prompt from the LangChain hub.
6. **Hallucination Grader**: Checks the generation against the retrieved facts. If the answer is not grounded, it loops back to regenerate.
7. **Answer Grader**: Verifies if the generated answer actually answers the user's question. If it does not, it triggers a Web Search to find new information.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python `>= 3.14`
- [Groq API Key](https://console.groq.com/)
- [Tavily API Key](https://tavily.com/)

### 2. Installation
Clone the repository and install the dependencies. If using `uv`:
```bash
uv sync
```
Or install via `pip`:
```bash
pip install -r requirements.txt
```
*(Dependencies are configured in [pyproject.toml](pyproject.toml))*

### 3. Environment Variables
Create a `.env` file in the root of the `agentic_rag` directory with the following keys:
```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
HF_TOKEN=your_huggingface_token_here
```

---

## 🚀 Running the Workflow

### Phase 1: Data Ingestion
Run the ingestion pipeline to parse the source documents and build the Chroma vector database:
```bash
python ingestion_pipeline.py
```
This script loads, splits, and embeds three articles on AI Agents, Prompt Engineering, and Adversarial Attacks by Lilian Weng, saving them into the local `./.chroma` directory.

### Phase 2: Query Execution
To run a query through the Agentic RAG graph:
```bash
python main.py
```
This compiles the LangGraph state machine, routes your question, and outputs the final graded answer.
