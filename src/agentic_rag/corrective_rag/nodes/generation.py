from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from ..state import GraphState
from dotenv import load_dotenv
load_dotenv()


llm = ChatOpenAI(model="gpt-4o")


# the RAG prompt from the Langchain prompt Hub(rlm/rag-prompt), pasted a plain text

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.\n"
            "Question: {question}\n"
            "Context: {context}\n"
            "Answer:",
        )
    ]
)

generation_chain = prompt | llm | StrOutputParser()

def generate(state:GraphState):
    """Generate an answer based on the question and retrieved documents."""
    question = state["question"]
    documents = state["documents"]
    generation = generation_chain.invoke({"question": question, "context": documents})
    return {"generation": generation, "documents": documents, "question": question}












