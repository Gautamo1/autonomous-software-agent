"""MCP (Model Context Protocol) tool client adapter."""
from __future__ import annotations

from contextlib import AsyncExitStack
from typing import List

from fastmcp import Client

from agent.mcp_protocol import MCP, Tool, ToolResult


def _extract_text(response) -> str:
    content = getattr(response, "content", None) or []
    parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        parts.append(text if isinstance(text, str) else str(item))
    return "\n".join(parts)


class MCPClient(MCP):
    def __init__(self, config: dict):
        self.config = config
        self.client = Client(config)
        self._exit_stack = AsyncExitStack()
        self.is_connected = False

    async def connect(self):
        if self.is_connected:
            return
        try:
            await self._exit_stack.enter_async_context(self.client)
            self.is_connected = True
        except Exception as e:
            await self.disconnect()
            raise RuntimeError(f"failed to connect to FastMCP server: {e}") from e

    async def disconnect(self):
        self.is_connected = False
        await self._exit_stack.aclose()
        self._exit_stack = AsyncExitStack()

    async def list_tools(self) -> List[Tool]:
        if not self.is_connected:
            raise RuntimeError("Client is not connected. Call connect() first.")

        response = await self.client.list_tools()
        tools: List[Tool] = []
        for tool in response:
            tools.append(
                Tool(
                    name=tool.name,
                    description=getattr(tool, "description", None) or "",
                    input_schema=getattr(tool, "input_schema", None) or {},
                )
            )
        return tools

    async def call_tool(self, name: str, arguments) -> ToolResult:
        if not self.is_connected:
            raise RuntimeError("Client is not connected. Call connect() first.")
        try:
            response = await self.client.call_tool(name, arguments)
            return ToolResult(
                content=_extract_text(response),
                is_error=bool(getattr(response, "is_error", False)),
            )
        except Exception as e:
            return ToolResult(content=f"Error occurred: {e}", is_error=True)
