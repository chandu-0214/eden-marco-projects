from pathlib import Path

from langgraph.graph import StateGraph, END, START
from unstructured import documents
from .nodes import generate, retrieve, grade_documents, web_search, answer_grader, hallucination_grader, question_router
from .const import RETRIEVE, GENERATE, GRADE_DOCUMENTS, WEB_SEARCH
from ..corrective_rag.state import GraphState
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

def grade_generation_grounded_in_documents_and_question(state: GraphState) -> str:
    """
    Grade the generated answer based on whether it is grounded in the retrieved documents.
    """
    print("check Hallucination")
    question = state.get("question")
    documents = state.get("documents")
    generation = state.get("generation")
    score = hallucination_grader.invoke({"documents": documents, "generation": generation})
    if hallucination_grade :=score.binary_score:
        score = answer_grader.invoke({"question": question, "generation": generation})
        if answer_grade := score.binary_score:
            return "useful"
        else:
            return "not_useful"
    else:
        return "not_supported"

def route_question(state: GraphState) -> str:
    """
    Route the user query to the most relevant datasource based on the current state.
    """
    print("Routing question")
    query = state.get("question")
    route = question_router.invoke({"query": query})
    if route.datasource == "vectorstore":
        return RETRIEVE
    else:
        return WEB_SEARCH


flow = StateGraph(GraphState)
flow.add_node(RETRIEVE, retrieve)
flow.add_node(GRADE_DOCUMENTS, grade_documents)
flow.add_node(GENERATE, generate)
flow.add_node(WEB_SEARCH, web_search)

# flow.set_entry_point(RETRIEVE)
flow.set_conditional_entry_point(route_question,{
    RETRIEVE: RETRIEVE,
    WEB_SEARCH: WEB_SEARCH,
})
flow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
flow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {
        GENERATE: GENERATE,
        WEB_SEARCH: WEB_SEARCH,
    },
)
flow.add_conditional_edges(
    GENERATE,
    grade_generation_grounded_in_documents_and_question,
    {
        "not_supported":GENERATE,
        "useful":END,
        "not_useful":WEB_SEARCH,
    }
)
flow.add_edge(WEB_SEARCH, GENERATE)
flow.add_edge(GENERATE, END)
app = flow.compile()
graph = app.get_graph()
if not any(edge.source == GENERATE and edge.target == END and not edge.conditional for edge in graph.edges):
    graph.add_edge(graph.nodes[GENERATE], graph.nodes[END])
# graph.draw_mermaid_png(output_file_path=Path(__file__).with_name("graph.png"))
print("Graph compiled.")