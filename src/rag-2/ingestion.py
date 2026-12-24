from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings


def load_and_store_documents(url):

    load_dotenv()

    # Initialize embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # Initialize Pinecone vector store
    vector_store = PineconeVectorStore(
        embedding=embeddings,
        index_name="rag-project"
    )

    # Load website content
    loader = WebBaseLoader(
        web_paths=(url,)
    )

    docs = loader.load()

    print("Total documents loaded:", len(docs))

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(docs)

    print("Total chunks created:", len(chunks))

    # Store documents in Pinecone
    vector_store.add_documents(chunks)

    print("Documents successfully stored in Pinecone!")


# Execute function
load_and_store_documents("https://ncr-portfolio.vercel.app/portfolio")