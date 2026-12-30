from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END, MessagesState

from .chains import reflection_chain, generation_chain


REFLECT = "reflect"
GENERATE = "generate"


def generation_node(state: MessagesState):
    response = generation_chain.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def reflection_node(state: MessagesState):
    response = reflection_chain.invoke({"messages": state["messages"]})
    return {"messages": [HumanMessage(content=response.content)]}


def should_continue(state: MessagesState) -> str:
    if len(state["messages"]) > 6:
        return END
    return REFLECT


builder = StateGraph(MessagesState)
builder.add_node(GENERATE, generation_node)
builder.add_node(REFLECT, reflection_node)
builder.set_entry_point(GENERATE)
builder.add_conditional_edges(
    GENERATE,
    should_continue,
    {
        REFLECT: REFLECT,
        END: END
    }
)
builder.add_edge(REFLECT, GENERATE)
flow = builder.compile()

# flow.get_graph().draw_mermaid_png(output_file_path="reflection.png")
print("Reflection graph generated and saved as reflection.png")

query = """ 
            Make this Tweet better:
            @LangchainAI
            - newely Tool calling feature is seriously underrated.
            after a Long wait , its here making the implementaion of agents much easier. agents across different models with function calling capabilities are now more accessible.
            # This feature is a game-changer for building more capable and flexible agents.
            # Excited to see what the community builds with this new capability!
            # Stay tuned for more updates and insights on how to leverage this feature effectively!
"""
input = HumanMessage(content=query)
result = flow.invoke({"messages": [input]})
for m in result["messages"]:
    m.pretty_print()


