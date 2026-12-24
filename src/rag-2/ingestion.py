from typing import Callable
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_store_documents(
    url: str, progress: Callable[[str, str], None] | None = None
) -> dict:
    """Load a page and index its chunks under a unique ingestion ID."""
    report = progress or (lambda _title, _detail: None)
    load_dotenv()
    report("Reading the website", f"Fetching content from {url}")
    docs = WebBaseLoader(web_paths=(url,), raise_for_status=True).load()
    if not docs or not any(doc.page_content.strip() for doc in docs):
        raise ValueError("The website did not return any readable text.")

    report("Breaking content into passages", f"Loaded {len(docs)} document(s).")
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(docs)
    if not chunks:
        raise ValueError("No passages could be created from the website.")
    source_id = str(uuid4())
    for chunk in chunks:
        chunk.metadata["rag_session"] = source_id
        chunk.metadata["source"] = url

    report(
        "Indexing passages",
        f"Creating embeddings and storing {len(chunks)} passages in Pinecone.",
    )
    vector_store = PineconeVectorStore(
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        index_name="rag-project",
    )
    vector_store.add_documents(chunks)
    report("Website ready", f"Indexed {len(chunks)} passages. You can now ask a question.")
    return {"source_id": source_id, "url": url, "chunks": len(chunks)}
