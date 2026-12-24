"""Tests for CLI parsing, wiring, approval prompt and exit codes."""
import asyncio
import time

import pytest

from agent import cli
from agent.config import AgentSettings
from agent.llm import LLMResponse, ToolCall
from agent.mcp_protocol import ToolResult


def _settings():
    return AgentSettings(
        model="settings-model",
        max_steps=6,
        timeout_seconds=42.5,
        mcp_config_path=cli.load_settings().mcp_config_path,
    )


def test_parse_args_uses_settings_defaults():
    args = cli.parse_args(["--workspace", "ws"], settings=_settings())
    assert args.workspace == "ws"
    assert args.model == "settings-model"
    assert args.max_steps == 6
    assert args.timeout == 42.5
    assert args.task is None
    assert args.yes is False


def test_parse_args_explicit_overrides():
    args = cli.parse_args(
        [
            "--workspace",
            "ws",
            "--model",
            "custom-model",
            "--max-steps",
            "3",
            "--timeout",
            "2.5",
            "--task",
            "fix the bug",
            "--yes",
        ],
        settings=_settings(),
    )
    assert (args.model, args.max_steps, args.timeout) == ("custom-model", 3, 2.5)
    assert args.task == "fix the bug"
    assert args.yes is True


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--workspace", "ws", "--max-steps", "0"],
        ["--workspace", "ws", "--max-steps", "-2"],
        ["--workspace", "ws", "--max-steps", "abc"],
        ["--workspace", "ws", "--timeout", "0"],
        ["--workspace", "ws", "--timeout", "-1"],
        ["--workspace", "ws", "--timeout", "abc"],
    ],
)
def test_parse_args_rejects_invalid_input(argv):
    with pytest.raises(SystemExit) as excinfo:
        cli.parse_args(argv, settings=_settings())
    assert excinfo.value.code == 2


def test_main_prints_result_and_passes_flags(monkeypatch, capsys):
    captured = {}

    async def fake_run(workspace, **kwargs):
        captured["workspace"] = workspace
        captured.update(kwargs)
        return "All done"

    monkeypatch.setattr(cli, "run", fake_run)
    rc = cli.main(
        [
            "--workspace",
            "ws",
            "--model",
            "m1",
            "--max-steps",
            "4",
            "--timeout",
            "7.5",
            "--task",
            "do it",
            "--yes",
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out == "All done\n"
    assert captured == {
        "workspace": "ws",
        "model": "m1",
        "max_steps": 4,
        "timeout": 7.5,
        "task": "do it",
        "auto_approve": True,
    }


def test_main_reports_errors_with_nonzero_exit(monkeypatch, capsys):
    async def failing_run(workspace, **kwargs):
        raise RuntimeError("model not found")

    monkeypatch.setattr(cli, "run", failing_run)
    rc = cli.main(["--workspace", "ws", "--task", "do it"])
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Error: model not found" in captured.err


def test_main_returns_130_on_keyboard_interrupt(monkeypatch, capsys):
    async def interrupted_run(workspace, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", interrupted_run)
    assert cli.main(["--workspace", "ws", "--task", "do it"]) == 130
    assert "Interrupted." in capsys.readouterr().err


@pytest.mark.parametrize(
    "answer,expected",
    [("y", True), ("Y", True), ("yes", True), (" YES ", True), ("", False), ("n", False), ("no", False), ("maybe", False)],
)
def test_interactive_approval_parses_answers(monkeypatch, answer, expected):
    monkeypatch.setattr("builtins.input", lambda prompt: answer)
    handler = cli.interactive_approval()
    assert asyncio.run(handler("write_file", {"path": "a"})) is expected


def test_interactive_approval_denies_on_eof(monkeypatch):
    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    handler = cli.interactive_approval()
    assert asyncio.run(handler("write_file", {"path": "a"})) is False


class FakeOllama:
    instances = []
    scripted = []

    def __init__(self, model_name, timeout=None):
        self.model_name = model_name
        self.timeout = timeout
        self.calls = []
        FakeOllama.instances.append(self)

    def chat(self, messages, tools):
        self.calls.append((list(messages), list(tools)))
        item = FakeOllama.scripted.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeMCP:
    instances = []

    def __init__(self, config):
        self.config = config
        self.connected = False
        self.disconnected = False
        self.call_calls = []
        FakeMCP.instances.append(self)

    async def connect(self):
        self.connected = True

    async def disconnect(self):
        self.disconnected = True

    async def list_tools(self):
        return []

    async def call_tool(self, name, arguments):
        self.call_calls.append((name, arguments))
        return ToolResult(content="tool ok", is_error=False)


@pytest.fixture
def fake_agent_deps(monkeypatch):
    FakeOllama.instances = []
    FakeOllama.scripted = [LLMResponse(content="Finished")]
    FakeMCP.instances = []
    monkeypatch.setattr(cli, "OllamaLLM", FakeOllama)
    monkeypatch.setattr(cli, "MCPClient", FakeMCP)
    return FakeOllama, FakeMCP


def test_run_wires_model_config_workspace_and_disconnects(tmp_path, fake_agent_deps):
    FakeOllamaCls, FakeMCPCls = fake_agent_deps
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    result = asyncio.run(
        cli.run(workspace, model="my-model", max_steps=2, timeout=5, task="  hello  ", auto_approve=True)
    )

    assert result == "Finished"
    llm = FakeOllamaCls.instances[0]
    assert llm.model_name == "my-model"
    assert llm.timeout == 5
    assert llm.calls[0][0][-1].content == "hello"
    mcp = FakeMCPCls.instances[0]
    assert mcp.connected is True
    assert mcp.disconnected is True
    assert mcp.config["mcpServers"]["filesystem"]["args"][-1] == str(workspace.resolve())
    assert mcp.config["mcpServers"]["git"]["args"][-1] == str(workspace.resolve())


def test_run_disconnects_when_llm_fails(tmp_path, fake_agent_deps):
    FakeOllamaCls, FakeMCPCls = fake_agent_deps
    FakeOllamaCls.scripted = [RuntimeError("llm down")]
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(RuntimeError, match="llm down"):
        asyncio.run(cli.run(workspace, task="hello", auto_approve=True))
    mcp = FakeMCPCls.instances[0]
    assert mcp.connected is True
    assert mcp.disconnected is True


def test_run_rejects_empty_task_before_connecting(tmp_path, fake_agent_deps):
    _FakeOllamaCls, FakeMCPCls = fake_agent_deps
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(ValueError, match="Task must not be empty"):
        asyncio.run(cli.run(workspace, task="   ", auto_approve=True))
    assert FakeMCPCls.instances[0].connected is False


def test_run_times_out_a_hanging_mcp_connect_and_disconnects(tmp_path, fake_agent_deps, monkeypatch):
    _FakeOllamaCls, FakeMCPCls = fake_agent_deps
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    created = []

    class HangingConnectMCP(FakeMCPCls):
        async def connect(self):
            created.append(self)
            await asyncio.Event().wait()

    monkeypatch.setattr(cli, "MCPClient", HangingConnectMCP)

    started = time.monotonic()
    with pytest.raises(cli.AgentTimeoutError, match="0.05s timeout"):
        asyncio.run(cli.run(workspace, task="do it", timeout=0.05, auto_approve=True))
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert created and created[0].disconnected is True


def test_run_auto_approve_allows_write_and_custom_handler_denies(tmp_path, fake_agent_deps):
    FakeOllamaCls, FakeMCPCls = fake_agent_deps
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    tool_call = ToolCall(name="write_file", arguments={"path": "a.txt", "content": "x"})

    # --yes path: approved automatically.
    FakeOllamaCls.instances = []
    FakeMCPCls.instances = []
    FakeOllamaCls.scripted = [
        LLMResponse(content="", tool_calls=[tool_call]),
        LLMResponse(content="Wrote it."),
    ]
    assert asyncio.run(cli.run(workspace, task="write", auto_approve=True)) == "Wrote it."
    assert FakeMCPCls.instances[0].call_calls == [("write_file", {"path": "a.txt", "content": "x"})]

    # Default (no --yes) uses interactive approval; inject a denying handler.
    FakeOllamaCls.instances = []
    FakeMCPCls.instances = []
    FakeOllamaCls.scripted = [
        LLMResponse(content="", tool_calls=[tool_call]),
        LLMResponse(content="Write denied."),
    ]
    result = asyncio.run(
        cli.run(
            workspace,
            task="write",
            approval_handler=lambda name, args: False,
        )
    )
    assert result == "Write denied."
    assert FakeMCPCls.instances[0].call_calls == []
