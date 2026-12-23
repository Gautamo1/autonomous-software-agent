"""Configuration loading and environment-driven runtime settings."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_MAX_STEPS = 8
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_MCP_CONFIG_PATH = Path(__file__).resolve().parents[2] / "mcp.json"
WORKSPACE_PLACEHOLDER = "${MCP_WORKSPACE_PATH}"


@dataclass(frozen=True)
class AgentSettings:
    model: str
    max_steps: int
    timeout_seconds: float
    mcp_config_path: Path


def _positive_number(name: str, default, cast):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default


def load_settings() -> AgentSettings:
    """Read CLI/runtime defaults from the environment.

    Invalid or non-positive numeric values fall back to safe defaults instead
    of crashing or disabling the bounds.
    """
    config_override = os.getenv("AGENT_MCP_CONFIG", "").strip()
    return AgentSettings(
        model=os.getenv("AGENT_OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL,
        max_steps=_positive_number("AGENT_MAX_STEPS", DEFAULT_MAX_STEPS, int),
        timeout_seconds=_positive_number(
            "AGENT_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, float
        ),
        mcp_config_path=Path(config_override) if config_override else DEFAULT_MCP_CONFIG_PATH,
    )


def _resolve_mcp_config_path() -> Path:
    override = os.getenv("AGENT_MCP_CONFIG", "").strip()
    return Path(override) if override else DEFAULT_MCP_CONFIG_PATH


def _inject_workspace(server_name: str, server: dict[str, Any], workspace: Path) -> list[str]:
    args = server.get("args")
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"MCP server '{server_name}' must define a string args list")

    if WORKSPACE_PLACEHOLDER in args:
        return [str(workspace) if arg == WORKSPACE_PLACEHOLDER else arg for arg in args]

    # Backwards-compatible behaviour for configs that appended the workspace last.
    if server_name in {"filesystem", "git"} and args:
        return [*args[:-1], str(workspace)]
    return list(args)


def load_config(workspace_path: str | Path) -> dict[str, Any]:
    """Load ``mcp.json`` and inject the resolved workspace path.

    The config path can be overridden with ``AGENT_MCP_CONFIG``. The workspace
    must be an existing directory so the agent cannot silently launch with a
    bogus path.
    """
    workspace = Path(workspace_path).expanduser().resolve()
    if not workspace.is_dir():
        raise ValueError(f"Workspace directory does not exist: {workspace}")

    config_path = _resolve_mcp_config_path()
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(config, dict) or not isinstance(config.get("mcpServers"), dict):
        raise ValueError(f"Invalid MCP config: expected an 'mcpServers' object in {config_path}")

    config = dict(config)
    servers: dict[str, Any] = {}
    for name, server in config["mcpServers"].items():
        if not isinstance(server, dict):
            raise ValueError(f"Invalid MCP server entry: {name}")
        server = dict(server)
        server["args"] = _inject_workspace(name, server, workspace)
        servers[name] = server
    config["mcpServers"] = servers
    return config
