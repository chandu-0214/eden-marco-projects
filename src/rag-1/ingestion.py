from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from regex import T

load_dotenv()

# Load the sample text file and split it into chunks for processing
file_path = Path(__file__).resolve().parent / "sample.txt"
text_docs = TextLoader(file_path=file_path, encoding="utf-8").load()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
).split_documents(text_docs)

# Embeddings and store in Vector DB
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name="rag-foundation"
)

print("Document ingestion and embedding storage completed successfully.")





