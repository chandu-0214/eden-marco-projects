import asyncio
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter


SERVER_FILE = Path(__file__).with_name(name="docs.py")


async def ask_docs(server_address):
    load_dotenv()
    async with MCPAdapter(server_address) as adapter:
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
                    {"role": "user", "content": "Which import lets create_agent use MCP tools with Langchain's built-in python integeration? Link the Guide."}
                ]
            }
        )
        for messages in result["messages"]:
            messages.pretty_print()




if __name__ == "__main__":
    print("Starting the documentation query with agents...")
    asyncio.run(ask_docs(server_address=SERVER_FILE))









