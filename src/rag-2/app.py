from dotenv import load_dotenv
from typing import Any
from langchain.chat_models import init_chat_model
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain.tools import tool

load_dotenv()


embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)
vector_store = PineconeVectorStore(
    index_name="rag-project",
    embedding=embeddings
)


model = init_chat_model("gpt-4o", temperature=0, max_tokens=2048,model_provider="openai")

# create a retriever tool
@tool(response_format="content_and_artifact")
def retrieve_documents(query: str):
    """Retrieve relevant documents from the vector store based on the query."""
    retriever = vector_store.as_retriever()
    retrived_docs=  retriever.invoke(query,k=4)
    # serialize the retrieved documents
    serialized = "\n\n".join(f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}" for doc in retrived_docs)
    return serialized, retrived_docs

tools = [retrieve_documents]

# create the Run LLM function

def run_llm(query: str) -> dict[str, Any]:
    """Run the RAG pipeline to answer the query using the available tools.
        Args:
            query (str): The input query to be answered by the RAG pipeline.
        Returns:
            dict: The response from the agent after processing the query.
    
    """
    system_prompt = "You are a helpful assistant that answers questions based on the provided documents." "Use the tool to find the information needed to answer the query. If the information is not available in the documents, respond that you don't know. Always provide citations for the information you use from the documents."
    agent = create_agent(model, tools, system_prompt=system_prompt)
    messages = [HumanMessage(content=query)]
    response = agent.invoke({"input": query, "messages": messages})

    # extract documents from Tool Message
    context_docs = []
    for message in response["messages"]:
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            context_docs.extend(message.artifact)
    return {
        "answer": response["messages"][-1].content,
        "context_docs": context_docs
    }





query = "How many years of experience does the person have and what is their highest level of education and what are the Techanical skills and what is their current job title and list all the companies he worked?" 
response = run_llm(query)
print(response["answer"])
print("Context Documents:")
for doc in response["context_docs"]:
    print(f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}\n")



