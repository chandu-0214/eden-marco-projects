from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from .react import tools, llm


load_dotenv()



system_message = """
    You are a helpful assistant that can use tools to answer questions.
"""
def run_agent(state: MessagesState) -> MessagesState:
    """Run the agent with the given state and return the updated state."""
    response = llm.invoke([SystemMessage(content=system_message), *state["messages"]])

    return {"messages": [response]}

tool_node = ToolNode(tools)
