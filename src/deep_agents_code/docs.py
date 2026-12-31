import re
from pathlib import Path
from typing import List

from fastmcp import FastMCP
import httpx


DOCS_URL = 'https://docs.langchain.com/llms-full.txt'
CACHE_FILE = Path(__file__).with_name('llms-full.txt')
DOWNLOAD_TIMEOUT_SECONDS = 60

def load_docs():
    if CACHE_FILE.exists():
        with CACHE_FILE.open(encoding='utf-8', newline='') as cache:
            text = cache.read()
    else:
        response = httpx.get(DOCS_URL, timeout=DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
        text = response.text
    pages = {}
    for section in re.split(r'(?m)^# [^\r\n]+\r?\nSource: ', text)[1:]:
        url, _, content = section.partition('\n')
        pages[url.strip()] = content.strip()
    
    if not pages:
        raise ValueError("No pages found in the documentation.")
    if not CACHE_FILE.exists():
        with CACHE_FILE.open('w', encoding='utf-8', newline='') as cache:
            cache.write(text)
    return pages


docs = load_docs()
server = FastMCP(name="mydocs")

@server.tool
def search_docs(query:str) -> List[str]:
    """Find the URLs by keyword or path , such as 'python/langchain/mcp'.

    Args:
        query (str): The search term to look for in the documentation.

    Returns:
        List[str]: A list of URLs of the pages that contain the query.
    """
    return [url for url in docs if query.lower() in url.lower()]


@server.tool
def read_doc(url: str) -> str:
    """Read the page using the exact URL returned by `search_docs`.

    Args:
        url (str): The URL of the documentation page to read.

    Returns:
        str: The content of the documentation page.
    """
    return docs.get(url, 'Page Not Found')


if __name__ == "__main__":
    server.run(transport="stdio")