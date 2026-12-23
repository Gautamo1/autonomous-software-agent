"""Tests for the FastMCP adapter with the FastMCP Client faked."""
import asyncio
from types import SimpleNamespace

import pytest

from agent import mcp_client as mcp_module
from agent.mcp_client import MCPClient
from agent.mcp_protocol import ToolResult


class FakeFastMCPClient:
    instances = []

    def __init__(self, config):
        self.config = config
        self.entered = 0
        self.exited = 0
        self.enter_error = None
        self.tools = []
        self.list_error = None
        self.call_result = None
        self.call_error = None
        self.call_calls = []
        FakeFastMCPClient.instances.append(self)

    async def __aenter__(self):
        if self.enter_error is not None:
            raise self.enter_error
        self.entered += 1
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.exited += 1
        return False

    async def list_tools(self):
        if self.list_error is not None:
            raise self.list_error
        return self.tools

    async def call_tool(self, name, arguments):
        self.call_calls.append((name, arguments))
        if self.call_error is not None:
            raise self.call_error
        return self.call_result


@pytest.fixture
def fake_client(monkeypatch):
    FakeFastMCPClient.instances = []
    monkeypatch.setattr(mcp_module, "Client", FakeFastMCPClient)
    return FakeFastMCPClient


def test_connect_disconnect_and_idempotent_connect(fake_client):
    client = MCPClient({"mcpServers": {}})
    inner = fake_client.instances[0]
    assert inner.config == {"mcpServers": {}}
    assert client.is_connected is False

    asyncio.run(client.connect())
    asyncio.run(client.connect())
    assert client.is_connected is True
    assert inner.entered == 1

    asyncio.run(client.disconnect())
    assert client.is_connected is False
    assert inner.exited == 1


def test_connect_failure_wraps_error_and_disconnects(fake_client):
    client = MCPClient({"mcpServers": {}})
    inner = fake_client.instances[0]
    inner.enter_error = OSError("npx not found")

    with pytest.raises(RuntimeError, match="failed to connect to FastMCP server: npx not found"):
        asyncio.run(client.connect())
    assert client.is_connected is False
    # Failed __aenter__ never entered the context; the stack was reset for retry.
    assert inner.exited == 0


def test_methods_require_connection(fake_client):
    client = MCPClient({"mcpServers": {}})
    with pytest.raises(RuntimeError, match="not connected"):
        asyncio.run(client.list_tools())
    with pytest.raises(RuntimeError, match="not connected"):
        asyncio.run(client.call_tool("read_file", {}))


def test_list_tools_maps_fields_and_defaults(fake_client):
    client = MCPClient({"mcpServers": {}})
    inner = fake_client.instances[0]
    inner.tools = [
        SimpleNamespace(
            name="read_file",
            description="Read a file",
            input_schema={"type": "object", "properties": {}},
        ),
        SimpleNamespace(name="bare"),
    ]
    asyncio.run(client.connect())
    tools = asyncio.run(client.list_tools())
    assert [(t.name, t.description, t.input_schema) for t in tools] == [
        ("read_file", "Read a file", {"type": "object", "properties": {}}),
        ("bare", "", {}),
    ]


def test_call_tool_joins_text_parts_and_propagates_error_flag(fake_client):
    client = MCPClient({"mcpServers": {}})
    inner = fake_client.instances[0]
    inner.call_result = SimpleNamespace(
        content=[
            SimpleNamespace(text="first line"),
            SimpleNamespace(text="second line"),
        ],
        is_error=True,
    )
    asyncio.run(client.connect())
    result = asyncio.run(client.call_tool("write_file", {"path": "a.txt"}))
    assert result == ToolResult(content="first line\nsecond line", is_error=True)
    assert inner.call_calls == [("write_file", {"path": "a.txt"})]


def test_call_tool_handles_empty_content_and_exceptions(fake_client):
    client = MCPClient({"mcpServers": {}})
    inner = fake_client.instances[0]
    asyncio.run(client.connect())

    inner.call_result = SimpleNamespace(content=[], is_error=False)
    assert asyncio.run(client.call_tool("list_directory", {})) == ToolResult(
        content="", is_error=False
    )

    inner.call_result = None
    inner.call_error = RuntimeError("transport closed")
    result = asyncio.run(client.call_tool("read_file", {"path": "x"}))
    assert result == ToolResult(content="Error occurred: transport closed", is_error=True)
