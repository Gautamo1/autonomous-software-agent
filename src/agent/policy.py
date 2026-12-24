"""Tool approval policy.

Read-only tools from the configured filesystem and git MCP servers run without
prompting. Every other tool (including unknown/third-party tools) requires
explicit user approval - fail closed.
"""
from __future__ import annotations

SAFE_TOOL_NAMES = frozenset(
    {
        # @modelcontextprotocol/server-filesystem (read-only operations)
        "read_file",
        "read_multiple_files",
        "list_directory",
        "directory_tree",
        "search_files",
        "get_file_info",
        "list_allowed_directories",
        # mcp-server-git (read-only operations)
        "git_status",
        "git_diff",
        "git_diff_staged",
        "git_diff_unstaged",
        "git_log",
        "git_show",
        "git_branch",
    }
)


def is_risky_tool(name: str) -> bool:
    """Return True unless ``name`` is a known read-only tool."""
    return name not in SAFE_TOOL_NAMES
