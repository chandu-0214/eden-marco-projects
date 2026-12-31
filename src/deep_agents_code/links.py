"""A secound local MCP server. Extract a hostname without fetching the page"""

from urllib.parse import urlparse
from fastmcp import FastMCP
server = FastMCP(name ="links")



@server.tool()
def extract_hostname(url: str) -> str:
    """Extract the hostname from a URL without fetching the page."""
    parsed_url = urlparse(url)
    return parsed_url.hostname or ""


if __name__ == "__main__":
    server.run(transport="stdio")









