from ..state import GraphState
from ..ingestion import retriever
from typing import Any, List, Dict


def retrieve_documents(state: GraphState) -> Dict[str, Any]:
    """
    Retrieves documents relevant to the given query using the retriever.
    Args:
        state (GraphState): The current state of the graph, containing the user's question.
    Returns:
        Dict[str, Any]: A dictionary containing the retrieved documents and the original question.
    """
    documents = retriever.invoke(state["question"])
    return {"documents": documents,"question": state["question"]}







