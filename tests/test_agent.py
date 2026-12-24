"""Behavioral tests for the LangGraph agent loop (LLM and MCP are fakes)."""
import asyncio
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent.agent_script import (
    Agent,
    AgentRuntime,
    AgentTimeoutError,
    SYSTEM_PROMPT,
    _content_to_text,
    build_agent_graph,
)
from agent.llm import LLMResponse, ToolCall
from agent.mcp_protocol import Tool, ToolResult


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools):
        self.calls.append((list(messages), list(tools)))
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of scripted responses")
        return self.responses.pop(0)


class AlwaysToolLLM:
    def __init__(self, name="read_file", arguments=None):
        self.name = name
        self.arguments = arguments or {"path": "hello.txt"}
        self.calls = []

    def chat(self, messages, tools):
        self.calls.append((list(messages), list(tools)))
        return LLMResponse(
            content="",
            tool_calls=[ToolCall(name=self.name, arguments=self.arguments)],
        )


class FakeMCP:
    def __init__(self, tools=None, results=None):
        self.tools = tools if tools is not None else [
            Tool(
                name="read_file",
                description="Read a file",
                input_schema={"type": "object", "properties": {}},
            ),
            Tool(
                name="list_directory",
                description="List a directory",
                input_schema={"type": "object", "properties": {}},
            ),
        ]
        self.results = list(results) if results is not None else []
        self.calls = []
        self.list_tools_calls = 0
        self.default_result = ToolResult(content="ok", is_error=False)

    async def list_tools(self):
        self.list_tools_calls += 1
        return self.tools

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.results:
            result = self.results.pop(0)
            if isinstance(result, BaseException):
                raise result
            return result
        return self.default_result


def _tool_call(name="read_file", arguments=None):
    return ToolCall(name=name, arguments=arguments or {"path": "hello.txt"})


def _run(agent, mcp, query="Update hello.txt", timeout=5.0):
    graph = build_agent_graph(agent)
    runtime = AgentRuntime(agent, graph, mcp, timeout_seconds=timeout)
    return asyncio.run(runtime.run(query))


def test_single_tool_call_roundtrip_uses_unique_id_and_success_status():
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call()]),
            LLMResponse(content="Done."),
        ]
    )
    mcp = FakeMCP(results=[ToolResult(content="hello", is_error=False)])
    agent = Agent(llm, mcp, max_steps=5)

    assert _run(agent, mcp) == "Done."
    assert mcp.calls == [("read_file", {"path": "hello.txt"})]
    assert len(llm.calls) == 2

    first_messages, first_tools = llm.calls[0]
    assert isinstance(first_messages[0], SystemMessage)
    assert first_messages[0].content == SYSTEM_PROMPT
    assert isinstance(first_messages[1], HumanMessage)
    assert first_messages[1].content == "Update hello.txt"
    assert [tool.name for tool in first_tools] == ["read_file", "list_directory"]

    second_messages = llm.calls[1][0]
    ai_message = next(m for m in second_messages if isinstance(m, AIMessage))
    tool_message = next(m for m in second_messages if isinstance(m, ToolMessage))
    call_id = ai_message.tool_calls[0]["id"]
    assert call_id.startswith("call_") and call_id != "call_0"
    assert ai_message.tool_calls[0]["name"] == "read_file"
    assert ai_message.tool_calls[0]["args"] == {"path": "hello.txt"}
    assert tool_message.tool_call_id == call_id
    assert tool_message.name == "read_file"
    assert tool_message.status == "success"
    assert tool_message.content == "hello"


def test_executes_all_tool_calls_from_one_turn_in_order():
    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    _tool_call("read_file", {"path": "a.txt"}),
                    _tool_call("list_directory", {"path": "."}),
                    _tool_call("read_file", {"path": "b.txt"}),
                ],
            ),
            LLMResponse(content="All read."),
        ]
    )
    mcp = FakeMCP(
        results=[
            ToolResult(content="A", is_error=False),
            ToolResult(content="listing", is_error=False),
            ToolResult(content="B", is_error=False),
        ]
    )
    agent = Agent(llm, mcp, max_steps=5)

    assert _run(agent, mcp) == "All read."
    assert [name for name, _ in mcp.calls] == ["read_file", "list_directory", "read_file"]
    assert [args for _, args in mcp.calls] == [
        {"path": "a.txt"},
        {"path": "."},
        {"path": "b.txt"},
    ]

    second_messages = llm.calls[1][0]
    ai_message = next(m for m in second_messages if isinstance(m, AIMessage))
    ai_ids = [call["id"] for call in ai_message.tool_calls]
    assert len(ai_ids) == 3 and len(set(ai_ids)) == 3
    tool_messages = [m for m in second_messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 3
    assert [m.tool_call_id for m in tool_messages] == ai_ids
    assert [m.content for m in tool_messages] == ["A", "listing", "B"]


def test_tool_call_ids_are_unique_across_turns():
    # Old code hardcoded id="call_0" on every turn, colliding in the transcript.
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call("read_file", {"path": "a"})]),
            LLMResponse(content="", tool_calls=[_tool_call("read_file", {"path": "b"})]),
            LLMResponse(content="Done."),
        ]
    )
    mcp = FakeMCP(
        results=[
            ToolResult(content="A", is_error=False),
            ToolResult(content="B", is_error=False),
        ]
    )
    assert _run(Agent(llm, mcp, max_steps=5), mcp) == "Done."

    all_ids = []
    for message in llm.calls[-1][0]:
        if isinstance(message, AIMessage):
            all_ids.extend(call["id"] for call in message.tool_calls)
    assert len(all_ids) == 2
    assert len(set(all_ids)) == 2
    assert "call_0" not in all_ids


def test_tool_result_is_error_is_propagated_to_model():
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call()]),
            LLMResponse(content="The file could not be read."),
        ]
    )
    mcp = FakeMCP(results=[ToolResult(content="ENOENT: no such file", is_error=True)])
    agent = Agent(llm, mcp, max_steps=5)

    assert _run(agent, mcp) == "The file could not be read."
    second_messages = llm.calls[1][0]
    tool_message = next(m for m in second_messages if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert tool_message.content == "ENOENT: no such file"


def test_tool_exception_becomes_error_message_and_loop_continues():
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call()]),
            LLMResponse(content="Recovered."),
        ]
    )
    mcp = FakeMCP(results=[RuntimeError("transport closed")])
    agent = Agent(llm, mcp, max_steps=5)

    assert _run(agent, mcp) == "Recovered."
    tool_message = next(m for m in llm.calls[1][0] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert "RuntimeError" in tool_message.content
    assert "transport closed" in tool_message.content


def test_risky_tool_is_denied_by_default_when_no_approval_handler():
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call("write_file", {"path": "a", "content": "x"})]),
            LLMResponse(content="I could not write the file because approval was denied."),
        ]
    )
    mcp = FakeMCP()
    agent = Agent(llm, mcp, max_steps=5)  # no approval handler -> deny

    result = _run(agent, mcp)
    assert result.startswith("I could not write")
    assert mcp.calls == []
    tool_message = next(m for m in llm.calls[1][0] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"
    assert "approval is required" in tool_message.content
    assert tool_message.name == "write_file"


def test_safe_tool_does_not_call_approval_handler():
    seen = []

    def handler(name, args):
        seen.append((name, args))
        return True

    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call("read_file", {"path": "a"})]),
            LLMResponse(content="Done."),
        ]
    )
    mcp = FakeMCP(results=[ToolResult(content="A", is_error=False)])
    assert _run(Agent(llm, mcp, max_steps=5, approval_handler=handler), mcp) == "Done."
    assert seen == []
    assert mcp.calls == [("read_file", {"path": "a"})]


@pytest.mark.parametrize("decision", [False, None, 0, "no"])
def test_risky_tool_denied_when_handler_rejects(decision):
    seen = []

    def handler(name, args):
        seen.append((name, args))
        return decision

    args = {"path": "a.txt", "content": "new"}
    llm = ScriptedLLM(
        [
            LLMResponse(content="", tool_calls=[_tool_call("write_file", args)]),
            LLMResponse(content="Denied."),
        ]
    )
    mcp = FakeMCP()
    assert _run(Agent(llm, mcp, max_steps=5, approval_handler=handler), mcp) == "Denied."
    assert seen == [("write_file", args)]
    assert mcp.calls == []
    tool_message = next(m for m in llm.calls[1][0] if isinstance(m, ToolMessage))
    assert tool_message.status == "error"


def test_risky_tool_runs_when_handler_approves_sync_and_async():
    for handler in (
        lambda name, args: True,
        lambda name, args: _async_true(),
    ):
        args = {"path": "a.txt", "content": "new"}
        llm = ScriptedLLM(
            [
                LLMResponse(content="", tool_calls=[_tool_call("write_file", args)]),
                LLMResponse(content="Written."),
            ]
        )
        mcp = FakeMCP(results=[ToolResult(content="ok", is_error=False)])
        result = _run(Agent(llm, mcp, max_steps=5, approval_handler=handler), mcp)
        assert result == "Written."
        assert mcp.calls == [("write_file", args)]
        tool_message = next(m for m in llm.calls[1][0] if isinstance(m, ToolMessage))
        assert tool_message.status == "success"


async def _async_true():
    return True


def test_handler_exception_fails_closed_and_mixed_batch_partially_executes():
    def exploding_handler(name, args):
        raise RuntimeError("prompt crashed")

    llm = ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    _tool_call("read_file", {"path": "a.txt"}),
                    _tool_call("write_file", {"path": "a.txt", "content": "x"}),
                ],
            ),
            LLMResponse(content="Read only."),
        ]
    )
    mcp = FakeMCP(results=[ToolResult(content="A", is_error=False)])
    agent = Agent(llm, mcp, max_steps=5, approval_handler=exploding_handler)

    assert _run(agent, mcp) == "Read only."
    assert mcp.calls == [("read_file", {"path": "a.txt"})]
    tool_messages = [m for m in llm.calls[1][0] if isinstance(m, ToolMessage)]
    assert [m.status for m in tool_messages] == ["success", "error"]
    assert "approval is required" in tool_messages[1].content


def test_max_steps_stops_runaway_tool_loop():
    llm = AlwaysToolLLM()
    mcp = FakeMCP()
    agent = Agent(llm, mcp, max_steps=3)

    result = _run(agent, mcp)
    assert "maximum of 3 agent steps" in result
    assert len(llm.calls) == 3
    assert len(mcp.calls) == 3


def test_max_steps_one_limits_llm_turns():
    llm = AlwaysToolLLM()
    mcp = FakeMCP()
    agent = Agent(llm, mcp, max_steps=1)
    result = _run(agent, mcp)
    assert "maximum of 1 agent steps" in result
    assert len(llm.calls) == 1
    assert len(mcp.calls) == 1


@pytest.mark.parametrize("bad", [0, -1, True, "2", 2.5, None])
def test_agent_rejects_invalid_max_steps(bad):
    if bad is None:
        # None means "use default", not invalid.
        assert Agent(ScriptedLLM([]), FakeMCP(), max_steps=None).max_steps == 8
        return
    with pytest.raises(ValueError, match="max_steps"):
        Agent(ScriptedLLM([]), FakeMCP(), max_steps=bad)


class SlowGraph:
    async def ainvoke(self, state, config=None):
        await asyncio.sleep(5)
        return state


def test_runtime_timeout_raises_agent_timeout_error_quickly():
    mcp = FakeMCP(tools=[])
    runtime = AgentRuntime(Agent(ScriptedLLM([]), mcp, max_steps=2), SlowGraph(), mcp, timeout_seconds=0.05)
    started = time.monotonic()
    with pytest.raises(AgentTimeoutError, match="0.05s timeout"):
        asyncio.run(runtime.run("do something"))
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert issubclass(AgentTimeoutError, TimeoutError)


@pytest.mark.parametrize("bad", [0, -1, "5", 0.0, True, None])
def test_runtime_rejects_invalid_timeout_and_query(bad, monkeypatch):
    mcp = FakeMCP(tools=[])
    if bad is None:
        # Default timeout is applied; empty query is rejected before any calls.
        runtime = AgentRuntime(Agent(ScriptedLLM([]), mcp, max_steps=2), SlowGraph(), mcp)
        assert runtime.timeout_seconds == 120.0
        with pytest.raises(ValueError, match="query"):
            asyncio.run(runtime.run("   "))
        with pytest.raises(ValueError, match="query"):
            asyncio.run(runtime.run(""))
        assert mcp.list_tools_calls == 0
        return
    with pytest.raises(ValueError, match="timeout_seconds"):
        AgentRuntime(Agent(ScriptedLLM([]), mcp, max_steps=2), SlowGraph(), mcp, timeout_seconds=bad)


def test_runtime_handles_multimodal_content_and_empty_state():
    class FakeGraph:
        def __init__(self, state):
            self.state = state

        async def ainvoke(self, state, config=None):
            return self.state

    mcp = FakeMCP(tools=[])
    agent = Agent(ScriptedLLM([]), mcp)
    runtime = AgentRuntime(agent, FakeGraph({"messages": []}), mcp, timeout_seconds=5)
    assert asyncio.run(runtime.run("q")) == ""

    class ContentMessage:
        content = [
            {"type": "text", "text": "line one"},
            {"type": "image_url", "image_url": "ignored"},
            "line two",
        ]

    runtime2 = AgentRuntime(agent, FakeGraph({"messages": [ContentMessage()]}), mcp, timeout_seconds=5)
    assert asyncio.run(runtime2.run("q")) == "line one\nline two"
    assert _content_to_text(None) == ""
    assert _content_to_text(123) == "123"


def test_runtime_passes_recursion_limit_scaled_to_max_steps():
    seen = {}

    class CapturingGraph:
        async def ainvoke(self, state, config=None):
            seen["config"] = config
            seen["state"] = state
            return {"messages": [AIMessage(content="ok")]}

    mcp = FakeMCP(tools=[])
    agent = Agent(ScriptedLLM([]), mcp, max_steps=20)
    runtime = AgentRuntime(agent, CapturingGraph(), mcp, timeout_seconds=5)
    assert asyncio.run(runtime.run("q")) == "ok"
    assert seen["config"] == {"recursion_limit": 45}
    assert seen["state"]["steps"] == 0
    assert [type(m).__name__ for m in seen["state"]["messages"]] == ["SystemMessage", "HumanMessage"]


class BlockingLLM:
    """Synchronous LLM that blocks like a hung Ollama HTTP call."""

    def __init__(self, release):
        self.release = release
        self.started = False

    def chat(self, messages, tools):
        self.started = True
        self.release.wait(5)
        return LLMResponse(content="late")


def test_runtime_timeout_fires_while_sync_llm_call_is_blocked():
    import threading

    release = threading.Event()
    llm = BlockingLLM(release)
    mcp = FakeMCP(tools=[])
    agent = Agent(llm, mcp, max_steps=2)
    runtime = AgentRuntime(agent, build_agent_graph(agent), mcp, timeout_seconds=0.05)

    async def main():
        started = time.monotonic()
        try:
            with pytest.raises(AgentTimeoutError, match="0.05s timeout"):
                await runtime.run("do something")
            return time.monotonic() - started
        finally:
            release.set()

    elapsed = asyncio.run(main())
    assert llm.started is True
    assert elapsed < 0.5


def test_async_llm_chat_is_awaited_directly():
    class AsyncLLM:
        def __init__(self):
            self.calls = []

        async def chat(self, messages, tools):
            self.calls.append((list(messages), list(tools)))
            return LLMResponse(content="async done")

    llm = AsyncLLM()
    mcp = FakeMCP(tools=[])
    agent = Agent(llm, mcp, max_steps=2)

    assert asyncio.run(AgentRuntime(agent, build_agent_graph(agent), mcp, timeout_seconds=5).run("q")) == "async done"
    assert len(llm.calls) == 1
