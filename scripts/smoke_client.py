"""Smoke-test a running docsearch server through a real MCP client.

Start the server first (python -m docsearch.server), then run this.
"""

import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

URL = "http://127.0.0.1:8765/mcp"


async def main() -> None:
    async with streamablehttp_client(URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("tools:", [t.name for t in tools.tools])
            result = await session.call_tool(
                "search_docs",
                {"query": "How does BM25 rank documents?", "top_k": 2},
            )
            payload = json.loads(result.content[0].text)
            print(json.dumps(payload, indent=2))
            result = await session.call_tool(
                "search_docs",
                {"query": "Who won the football match last night?"},
            )
            payload = json.loads(result.content[0].text)
            print("unanswerable ->", payload["status"])


if __name__ == "__main__":
    asyncio.run(main())
