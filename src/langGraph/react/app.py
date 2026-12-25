from re import S

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph, END
from .nodes import run_agent, tool_node


load_dotenv()






AGENT_REASON = "agent_reason"
ACT = "act"
LAST = -1

def should_continue(state: MessagesState) -> str:
    if not state["messages"][LAST].tool_calls:
        return END
    return ACT

flow = StateGraph(MessagesState)
flow.add_node(AGENT_REASON, run_agent)
flow.set_entry_point(AGENT_REASON)
flow.add_node(ACT, tool_node)

flow.add_conditional_edges(AGENT_REASON, should_continue,{
    END: END,
    ACT: ACT
})
flow.add_edge(ACT, AGENT_REASON)

app_flow = flow.compile()
app_flow.get_graph().draw_mermaid_png(output_file_path="graph.png")

# print("graph compiled and saved as graph.png")

query = 'what is the current weather in Bengaluru and what triple of Rs.445'
response = app_flow.invoke({"messages": [HumanMessage(content=query)]})
# using prety print
for m in response["messages"]:
    m.pretty_print()














