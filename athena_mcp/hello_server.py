from mcp.server.fastmcp import FastMCP

mcp = FastMCP("athena-hello")


@mcp.tool()
def add_numbers(a: float, b: float) -> str:
    """Add two numbers. Use this when the user asks you to add numbers together."""
    return str(a + b)


if __name__ == "__main__":
    mcp.run(transport="stdio")