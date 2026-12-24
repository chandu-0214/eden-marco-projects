from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import os

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "rag-foundation"
if index_name not in pc.list_indexes():
    pc.create_index(
        name=index_name,
        dimension=1536, #text-embedding-3-small"
        metric="cosine",
        vector_type="dense",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

print("Index created successfully.")













