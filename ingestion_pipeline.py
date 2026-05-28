from dotenv import load_dotenv
from h11._abnf import chunk_size
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface.embeddings import HuggingFaceEndpointEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


embeddings = HuggingFaceEndpointEmbeddings(model="microsoft/harrier-oss-v1-0.6b")

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

# convert url to documents
docs = [WebBaseLoader(url).load() for url in urls]
# Flatten into one list

flattened_docs = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)

document_splits = text_splitter.split_documents(flattened_docs)

# Save to vectorestore
# vectorstore = Chroma.from_documents(
#     documents=document_splits, collection_name="rag-chroma",
#     embedding=embeddings,
#     persist_directory="./.chroma"
# )


retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=embeddings,
).as_retriever()
