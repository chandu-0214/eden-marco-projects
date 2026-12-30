from pathlib import Path

from langgraph.graph import StateGraph, END, START
from .nodes import generate, retrieve, grade_documents, web_search
from .const import RETRIEVE, GENERATE, GRADE_DOCUMENTS, WEB_SEARCH
from .state import GraphState
from dotenv import load_dotenv
load_dotenv()



def decide_to_generate(state: GraphState) -> str:
    """
    Decide whether to generate an answer or perform a web search based on the current state.
    """
    if state.get("web_search"):
        return WEB_SEARCH
    else:
        return GENERATE


flow = StateGraph(GraphState)
flow.add_node(RETRIEVE, retrieve)
flow.add_node(GRADE_DOCUMENTS, grade_documents)
flow.add_node(GENERATE, generate)
flow.add_node(WEB_SEARCH, web_search)

flow.set_entry_point(RETRIEVE)
flow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
flow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {
        GENERATE: GENERATE,
        WEB_SEARCH: WEB_SEARCH,
    },
)
flow.add_edge(WEB_SEARCH, GENERATE)
flow.add_edge(GENERATE, END)
app = flow.compile()
# app.get_graph().draw_mermaid_png(output_file_path=Path(__file__).with_name("graph.png"))
print("Graph compiled.")