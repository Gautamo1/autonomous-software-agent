"""Tests for the Ollama adapter with the network call mocked."""
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import llm as llm_module
from agent.llm import OllamaLLM
from agent.mcp_protocol import Tool


def _tool():
    return Tool(
        name="read_file",
        description="Read a file",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )


def test_create_tool_extracts_schema_and_defaults():
    adapter = OllamaLLM("test-model")
    definition = adapter.create_tool(_tool())
    assert definition == {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    bare = Tool(name="ping", description="d", input_schema={})
    assert adapter.create_tool(bare)["function"]["parameters"] == {
        "type": "object",
        "properties": {},
        "required": [],
    }
    assert len(adapter.create_tools([_tool(), bare])) == 2


def test_serialize_message_maps_roles_and_tool_metadata():
    adapter = OllamaLLM("test-model")
    assert adapter.serialize_message(SystemMessage(content="sys")) == {
        "role": "system",
        "content": "sys",
    }
    assert adapter.serialize_message(HumanMessage(content="hi")) == {
        "role": "user",
        "content": "hi",
    }
    ai = AIMessage(
        content="calling",
        tool_calls=[{"name": "read_file", "args": {"path": "a.txt"}, "id": "call_x"}],
    )
    assert adapter.serialize_message(ai) == {
        "role": "assistant",
        "content": "calling",
        "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.txt"}}}],
    }
    tool_msg = ToolMessage(content="file body", name="read_file", tool_call_id="call_x")
    assert adapter.serialize_message(tool_msg) == {
        "role": "tool",
        "content": "file body",
        "tool_name": "read_file",
    }


def test_chat_parses_multiple_tool_calls_without_debug_print(monkeypatch, capsys):
    captured = {}

    def fake_chat(model, messages, tools):
        captured.update(model=model, messages=messages, tools=tools)
        return SimpleNamespace(
            message=SimpleNamespace(
                content="thinking",
                tool_calls=[
                    SimpleNamespace(function=SimpleNamespace(name="read_file", arguments={"path": "a"})),
                    SimpleNamespace(function=SimpleNamespace(name="list_directory", arguments=None)),
                ],
            )
        )

    monkeypatch.setattr(llm_module, "chat", fake_chat)
    adapter = OllamaLLM("qwen-test")
    response = adapter.chat(
        messages=[HumanMessage(content="please read")],
        tools=[_tool()],
    )

    assert response.content == "thinking"
    assert [(c.name, c.arguments) for c in response.tool_calls] == [
        ("read_file", {"path": "a"}),
        ("list_directory", {}),
    ]
    assert captured["model"] == "qwen-test"
    assert captured["messages"] == [{"role": "user", "content": "please read"}]
    assert captured["tools"][0]["function"]["name"] == "read_file"
    # The old implementation printed the raw response to stdout on every call.
    assert capsys.readouterr().out == ""


def test_chat_with_no_tool_calls_returns_empty_list(monkeypatch):
    monkeypatch.setattr(
        llm_module,
        "chat",
        lambda **kwargs: SimpleNamespace(message=SimpleNamespace(content="final", tool_calls=None)),
    )
    response = OllamaLLM("m").chat(messages=[HumanMessage(content="q")], tools=[])
    assert response.content == "final"
    assert response.tool_calls == []
