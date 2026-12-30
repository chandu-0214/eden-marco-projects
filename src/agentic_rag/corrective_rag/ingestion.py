from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings


load_dotenv()


urls=["https://lilianweng.github.io/posts/2023-06-23-agent/","https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/","https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=1000, chunk_overlap=200)
docs_split = text_splitter.split_documents(docs_list)

embeddings = OpenAIEmbeddings()
# we comment it because we already have the vectorstore persisted on disk

# vectorstore = Chroma.from_documents(documents=docs_split, embedding=embeddings,collection_name="corrective-rag-chroma",persist_directory="./.chroma_db")


retriever = Chroma(collection_name="corrective-rag-chroma", persist_directory="./.chroma_db", embedding_function=embeddings).as_retriever()












