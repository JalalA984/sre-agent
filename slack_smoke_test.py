"""Standalone smoke test for the Slack MCP server.

Boots the MCP server via npx, lists its tools, and posts a single test
message to #incidents. Isolates Slack integration from the LangGraph
agent so we can debug each layer independently.

Run:  python slack_smoke_test.py
Expected: "Loaded N tool(s)..." printed, and a new message in #incidents.
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

SLACK_BOT_TOKEN = os.environ["SLACK_BOT_TOKEN"]
SLACK_TEAM_ID = os.environ["SLACK_TEAM_ID"]
SLACK_CHANNEL_ID = os.environ["SLACK_CHANNEL_ID"]

# On Windows, Python's subprocess resolves `npx` to `npx.cmd`; without the
# `.cmd` suffix the MCP stdio client fails to spawn the server.
NPX = "npx.cmd" if sys.platform == "win32" else "npx"


async def main():
    """Spawn the Slack MCP server, list its tools, post a test message to #incidents."""
    client = MultiServerMCPClient(
        {
            "slack": {
                "command": NPX,
                "args": ["-y", "@modelcontextprotocol/server-slack"],
                "transport": "stdio",
                "env": {
                    "SLACK_BOT_TOKEN": SLACK_BOT_TOKEN,
                    "SLACK_TEAM_ID": SLACK_TEAM_ID,
                },
            }
        }
    )

    tools = await client.get_tools()
    print(f"Loaded {len(tools)} tool(s) from Slack MCP:")
    for t in tools:
        print(f"  - {t.name}")

    post = next((t for t in tools if t.name == "slack_post_message"), None)
    if post is None:
        raise RuntimeError("slack_post_message not found: check the MCP server output above")

    result = await post.ainvoke(
        {
            "channel_id": SLACK_CHANNEL_ID,
            "text": "hello from sre-agent: MCP smoke test",
        }
    )
    print("\nPost result:")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
