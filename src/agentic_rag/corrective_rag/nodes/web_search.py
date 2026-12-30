from typing import List, Dict, Any
from langchain_core.documents import Document
from ..state import GraphState
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    """
    Perform a web search based on the user's question.
    Args:
        state (GraphState): The current state of the graph, containing the user's question.
    Returns:
        Dict[str, Any]: The web search results.
    """
    print("performing web search")
    question = state["question"]
    documents = state.get("documents", [])
    search_results = web_search_tool.invoke({"query": question})["results"]
    joined_tavily_results = "\n".join([result["content"] for result in search_results])
    web_results = Document(page_content=joined_tavily_results)
    if documents is not None:
        documents.append(web_results)
    else:
        documents = [web_results]
    return {"documents": documents, "question": question,}


