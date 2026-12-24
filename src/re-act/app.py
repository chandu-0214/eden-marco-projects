from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from typing import List

load_dotenv()

## define llm
llm = ChatOpenAI(
    model="gpt-4o-mini"
)
# tavily_client = TavilyClient()
# @tool
# def search_web(query: str) -> str:
#     """
#         Tool that search over internet
#         Args:
#             query (str): The search query.
#         Returns:
#             str: The search results.
#     """
#     # Implement the web search logic here
#     results = tavily_client.search(query, max_results=1)
#     return str(results)

tools = [TavilySearch()]
class AgentResponse(BaseModel):
    response: str = Field(..., description="The final response from the agent")
agent = create_agent(llm, tools, response_format=AgentResponse)
response = agent.invoke({"messages": [HumanMessage(content="What is the weather in Bengaluru and provide the forecast for the next 3 days?")]})



for m in response["messages"]:
    m.pretty_print()



















