from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

load_dotenv()

# Define the tools available for the agent
@tool
def search_tool(query: str) -> str:
    """Search the web for a given query."""
    search = TavilySearch()
    return search.run(query, max_results=1)
@tool
def triple(num:float) -> float:
    """Triple the given number."""
    return num * 3

tools = [search_tool, triple]

## define llm
llm = ChatGroq(
    model="openai/gpt-oss-120b"
).bind_tools(tools)






