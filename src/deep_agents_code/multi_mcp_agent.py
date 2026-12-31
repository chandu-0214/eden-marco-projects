"""A multi-MCP agent example using LangChain's built-in Python integration."""

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter
from fastmcp import Client
from fastmcp.client.group import ClientGroup


DOCS_SERVER_FILE = Path(__file__).with_name(name="docs.py")
LINKS_SERVER_FILE = Path(__file__).with_name(name="links.py")

async def main():
    load_dotenv()
    group = ClientGroup(
        clients={
            "docs": Client(transport="http://127.0.0.1:8000/mcp"),
            "links": Client(transport=LINKS_SERVER_FILE),
        }
    )
    async with MCPAdapter(group) as adapter:
        print("mcp client",type(adapter.client).__name__)
        tools = await adapter.list_tools()
        model = init_chat_model(model="gpt-4o")
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt="Check the official documentation before answering."
        )
        result = await agent.ainvoke(
            input={
                "messages":[
                    {"role": "user", "content": "Which import lets create_agent use MCP tools with Langchain's built-in python integeration and search with -'python/langchain/mcp' to get the links? Link the Guide. and give me the Host Name of the documentation site."}
                ]
            }
        )
        for messages in result["messages"]:
            messages.pretty_print()




if __name__ == "__main__":
    print("Starting the documentation query with agents...")
    asyncio.run(main=main())









