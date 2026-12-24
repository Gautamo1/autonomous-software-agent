"""Utility: connect to the configured MCP servers and print their tools."""
from __future__ import annotations

import argparse
import asyncio
from typing import Sequence

from agent.config import load_config
from agent.mcp_client import MCPClient


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="List tools exposed by the configured MCP servers")
    parser.add_argument(
        "--workspace",
        default="src/workspace",
        help="Path injected into the MCP server configuration",
    )
    return parser.parse_args(argv)


async def inspect(workspace: str) -> None:
    config = load_config(workspace)
    client = MCPClient(config)
    try:
        print("Connecting to FastMCP server...")
        await client.connect()
        print(f"Connected: {client.is_connected}")

        print("\n--- Fetching Tools ---")
        tools = await client.list_tools()
        for tool in tools:
            print(f"Tool Name: {tool.name}")
            print(f"Description: {tool.description}")
            print(f"Schema: {tool.input_schema}\n")
    finally:
        print("\nDisconnecting...")
        await client.disconnect()
        print(f"Connected: {client.is_connected}")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    asyncio.run(inspect(args.workspace))


if __name__ == "__main__":
    main()
