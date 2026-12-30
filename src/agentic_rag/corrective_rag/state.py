from typing import List, TypedDict

class GraphState(TypedDict):
    """
    Represents the state of the graph in the corrective RAG system.
    Attributes:
        question (str): The user's question.
        documents (List[str]): A list of documents relevant to the query.
        web_search (bool): Indicates whether a web search was performed.
        generation (str): The LLM's generated response based on the documents and web search results.
    
    """
    question: str
    documents: List[str]
    web_search: bool
    generation: str 





















