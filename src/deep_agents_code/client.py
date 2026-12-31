import asyncio
from pathlib import Path
from fastmcp import Client


SERVER_FILE = Path(__file__).with_name(name="docs.py")


async def main():
    async with Client(SERVER_FILE) as client:
        tools = await client.list_tools()
        print(tools)
        # Example of calling a tool (replace 'tool_name' with an actual tool name)
        result = await client.call_tool('search_docs', arguments={"query": "python/langchain/mcp"})
        for url in result.data:
            print(url)

        input_url = input("Enter a URL: ").strip()
        page = await client.call_tool('read_doc', arguments={"url": input_url})
        print(page.data)


if __name__ == "__main__":
    asyncio.run(main())

