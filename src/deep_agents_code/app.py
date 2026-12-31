from os import read

from isort.wrap import line

from .docs import search_docs, read_doc
for url in search_docs('python/langchain/mcp'):
    print(f"URL: {url}")
    # print(read_doc(url))



guide = read_doc('https://docs.langchain.com/oss/python/langchain/mcp/index')
for line in guide.splitlines():
    if "import MCP" in line:
        print(line)
    







