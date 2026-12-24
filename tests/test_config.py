"""Tests for config loading, environment settings and tool approval policy."""
import json
from pathlib import Path

import pytest

from agent import config
from agent.config import AgentSettings, load_config, load_settings
from agent.policy import is_risky_tool


def _write_config(tmp_path: Path, payload) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_default_mcp_json_uses_portable_commands_and_placeholders():
    raw = json.loads(config.DEFAULT_MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    servers = raw["mcpServers"]
    assert servers["filesystem"]["command"] == "npx"
    assert servers["git"]["command"] == "uvx"
    assert all(".cmd" not in server["command"].lower() for server in servers.values())
    assert config.WORKSPACE_PLACEHOLDER in servers["filesystem"]["args"]
    assert config.WORKSPACE_PLACEHOLDER in servers["git"]["args"]


def test_load_config_injects_resolved_workspace_into_default_template(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    cfg = load_config(workspace)
    resolved = str(workspace.resolve())
    assert cfg["mcpServers"]["filesystem"]["args"] == [
        "-y",
        "@modelcontextprotocol/server-filesystem",
        resolved,
    ]
    assert cfg["mcpServers"]["git"]["args"] == ["mcp-server-git", "--repository", resolved]
    # Input file is not mutated.
    raw = json.loads(config.DEFAULT_MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    assert raw["mcpServers"]["filesystem"]["args"][-1] == config.WORKSPACE_PLACEHOLDER


def test_load_config_env_override_replaces_all_placeholders(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    custom = _write_config(
        tmp_path,
        {
            "mcpServers": {
                "custom": {
                    "command": "tool",
                    "args": ["--root", "${MCP_WORKSPACE_PATH}", "--mirror", "${MCP_WORKSPACE_PATH}"],
                },
                "unknown": {"command": "other", "args": ["--flag"]},
            }
        },
    )
    monkeypatch.setenv("AGENT_MCP_CONFIG", str(custom))
    cfg = load_config(workspace)
    resolved = str(workspace.resolve())
    assert cfg["mcpServers"]["custom"]["args"] == ["--root", resolved, "--mirror", resolved]
    assert cfg["mcpServers"]["unknown"]["args"] == ["--flag"]


def test_load_config_legacy_args_without_placeholder_replace_last_arg(tmp_path, monkeypatch):
    workspace = tmp_path / "legacy ws"
    workspace.mkdir()
    custom = _write_config(
        tmp_path,
        {
            "mcpServers": {
                "filesystem": {"command": "npx", "args": ["-y", "server", "/old/path"]},
                "git": {"command": "uvx", "args": ["mcp-server-git", "--repository", "/old"]},
            }
        },
    )
    monkeypatch.setenv("AGENT_MCP_CONFIG", str(custom))
    cfg = load_config(workspace)
    assert cfg["mcpServers"]["filesystem"]["args"][-1] == str(workspace.resolve())
    assert cfg["mcpServers"]["git"]["args"][-1] == str(workspace.resolve())


def test_load_config_requires_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="Workspace directory does not exist"):
        load_config(tmp_path / "missing")


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"servers": {}}, "mcpServers"),
        ({"mcpServers": []}, "mcpServers"),
        ({"mcpServers": {"filesystem": "npx"}}, "Invalid MCP server entry"),
        ({"mcpServers": {"filesystem": {"command": "npx"}}}, "args list"),
        ({"mcpServers": {"filesystem": {"command": "npx", "args": "not-a-list"}}}, "args list"),
        ({"mcpServers": {"filesystem": {"command": "npx", "args": [1, 2]}}}, "args list"),
    ],
)
def test_load_config_rejects_malformed_config(tmp_path, monkeypatch, payload, match):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    custom = _write_config(tmp_path, payload)
    monkeypatch.setenv("AGENT_MCP_CONFIG", str(custom))
    with pytest.raises(ValueError, match=match):
        load_config(workspace)


def _clear_settings_env(monkeypatch):
    for name in (
        "AGENT_OLLAMA_MODEL",
        "AGENT_MAX_STEPS",
        "AGENT_TIMEOUT_SECONDS",
        "AGENT_MCP_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)


def test_load_settings_defaults(monkeypatch):
    _clear_settings_env(monkeypatch)
    settings = load_settings()
    assert settings == AgentSettings(
        model=config.DEFAULT_OLLAMA_MODEL,
        max_steps=config.DEFAULT_MAX_STEPS,
        timeout_seconds=config.DEFAULT_TIMEOUT_SECONDS,
        mcp_config_path=config.DEFAULT_MCP_CONFIG_PATH,
    )


def test_load_settings_reads_environment(monkeypatch, tmp_path):
    _clear_settings_env(monkeypatch)
    custom = tmp_path / "custom.json"
    monkeypatch.setenv("AGENT_OLLAMA_MODEL", "llama-test")
    monkeypatch.setenv("AGENT_MAX_STEPS", "5")
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("AGENT_MCP_CONFIG", str(custom))
    settings = load_settings()
    assert settings == AgentSettings(
        model="llama-test",
        max_steps=5,
        timeout_seconds=12.5,
        mcp_config_path=custom,
    )


@pytest.mark.parametrize(
    "steps,timeout,expected_steps,expected_timeout",
    [
        ("0", "0", config.DEFAULT_MAX_STEPS, config.DEFAULT_TIMEOUT_SECONDS),
        ("-3", "-1.5", config.DEFAULT_MAX_STEPS, config.DEFAULT_TIMEOUT_SECONDS),
        ("abc", "xyz", config.DEFAULT_MAX_STEPS, config.DEFAULT_TIMEOUT_SECONDS),
        (" 2 ", " 3.5 ", 2, 3.5),
    ],
)
def test_load_settings_falls_back_on_invalid_numbers(
    monkeypatch, steps, timeout, expected_steps, expected_timeout
):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("AGENT_MAX_STEPS", steps)
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", timeout)
    settings = load_settings()
    assert settings.max_steps == expected_steps
    assert settings.timeout_seconds == expected_timeout


def test_blank_model_env_falls_back_to_default(monkeypatch):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("AGENT_OLLAMA_MODEL", "   ")
    assert load_settings().model == config.DEFAULT_OLLAMA_MODEL


@pytest.mark.parametrize(
    "name",
    [
        "read_file",
        "read_multiple_files",
        "list_directory",
        "directory_tree",
        "search_files",
        "get_file_info",
        "list_allowed_directories",
        "git_status",
        "git_diff",
        "git_diff_staged",
        "git_diff_unstaged",
        "git_log",
        "git_show",
        "git_branch",
    ],
)
def test_known_read_only_tools_are_not_risky(name):
    assert is_risky_tool(name) is False


@pytest.mark.parametrize(
    "name",
    [
        "write_file",
        "edit_file",
        "create_directory",
        "move_file",
        "git_commit",
        "git_add",
        "git_reset",
        "git_create_branch",
        "git_checkout",
        "unknown_tool",
        "",
    ],
)
def test_mutating_and_unknown_tools_require_approval(name):
    assert is_risky_tool(name) is True
