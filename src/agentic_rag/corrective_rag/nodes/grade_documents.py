from typing import List, Dict, Any
from ..state import GraphState

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


llm = ChatOpenAI(model="gpt-4o")

class GradeDocument(BaseModel):
    """Binary score for relevance check on retrieved documents.
    
    """
    binary_score: str = Field(..., description="Documents are relevant to the question , 'Yes' or 'No'")


structured_llm_grader = llm.with_structured_output(GradeDocument)

system_prompt = """
You are a helpful assistant that grades the relevance of retrieved documents to a given question.
If the documents contains keyword(s) or semantic meaning that are relevant to the question, assign a score of 'Yes'. Otherwise, assign a score of 'No'.
For each document, provide a binary score of 'Yes' if the document is relevant to the question, and 'No' if it is not.
"""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "Retrieved documents : \n\n{documents} User Question ; \n\n{question}"),
    ]
)

grade_chain = grade_prompt | structured_llm_grader

def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Keep relevant documents and request a web search only when none are relevant.
    Args:
        state (GraphState): The current state of the graph, containing the retrieved documents and the user's question.
    Returns:
        Dict[str, Any]: Filter out the irrelevant documents and updated web_search flag.
    """

    print("check documents relevance")
    question = state["question"]
    documents = state["documents"]
    filtered_documents = []

    for doc in documents:
        grade = grade_chain.invoke({"documents": doc.page_content, "question": question})
        if grade.binary_score == "Yes":
            filtered_documents.append(doc)

    web_search = not filtered_documents
    return {"documents": filtered_documents, "question": question, "web_search": web_search}








