"""Command-line entry point for the autonomous software agent."""
from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Awaitable, Callable, Sequence

from agent.agent_script import Agent, AgentRuntime, AgentTimeoutError, build_agent_graph
from agent.config import AgentSettings, load_config, load_settings
from agent.llm import OllamaLLM
from agent.mcp_client import MCPClient

ApprovalHandler = Callable[[str, dict], bool | Awaitable[bool]]


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    settings: AgentSettings | None = None,
):
    settings = settings or load_settings()
    parser = argparse.ArgumentParser(
        prog="autonomous-software-agent",
        description=(
            "Run a bounded, approval-gated coding agent that uses Ollama and MCP tools "
            "inside a workspace directory."
        ),
    )
    parser.add_argument(
        "--workspace",
        required=True,
        help="Path exposed to the MCP filesystem and git servers",
    )
    parser.add_argument(
        "--model",
        default=settings.model,
        help=f"Ollama model name (default: {settings.model}; env AGENT_OLLAMA_MODEL)",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=settings.max_steps,
        help=f"Maximum number of LLM turns (default: {settings.max_steps}; env AGENT_MAX_STEPS)",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=settings.timeout_seconds,
        help=(
            "Overall run timeout in seconds "
            f"(default: {settings.timeout_seconds:g}; env AGENT_TIMEOUT_SECONDS)"
        ),
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Task text; prompts interactively on stdin when omitted",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Auto-approve every tool call, including file writes and git mutations. "
            "Off by default: risky tools prompt and are denied if stdin is unavailable."
        ),
    )
    return parser.parse_args(argv)


def interactive_approval() -> ApprovalHandler:
    """Prompt on stdin before running a tool; EOF/any non-yes answer denies."""

    async def approve(name: str, arguments: dict) -> bool:
        try:
            answer = await asyncio.to_thread(
                input, f"Approve tool '{name}' with arguments {arguments}? [y/N]: "
            )
        except EOFError:
            return False
        return answer.strip().lower() in {"y", "yes"}

    return approve


async def run(
    workspace_path,
    *,
    model: str | None = None,
    max_steps: int | None = None,
    timeout: float | None = None,
    task: str | None = None,
    auto_approve: bool = False,
    settings: AgentSettings | None = None,
    approval_handler: ApprovalHandler | None = None,
) -> str:
    settings = settings or load_settings()
    model = settings.model if model is None else model
    max_steps = settings.max_steps if max_steps is None else max_steps
    timeout = settings.timeout_seconds if timeout is None else timeout

    config = load_config(workspace_path)
    # Bound each individual Ollama HTTP request by the run timeout as well;
    # cancelling an asyncio task does not stop a thread blocked on a socket.
    llm = OllamaLLM(model, timeout=timeout)
    mcp = MCPClient(config)

    if approval_handler is None:
        approval_handler = (lambda name, args: True) if auto_approve else interactive_approval()

    if task is None:
        task = await asyncio.to_thread(input, "Task: ")
    if not task.strip():
        raise ValueError("Task must not be empty")

    loop = asyncio.get_running_loop()
    deadline = loop.time() + float(timeout)

    def remaining() -> float:
        left = deadline - loop.time()
        if left <= 0:
            raise AgentTimeoutError(f"Agent run exceeded the {timeout:g}s timeout")
        return left

    try:
        # Connection setup shares the overall deadline instead of running
        # outside the runtime timeout.
        await asyncio.wait_for(mcp.connect(), timeout=remaining())
        agent = Agent(llm, mcp, max_steps=max_steps, approval_handler=approval_handler)
        graph = build_agent_graph(agent)
        runtime = AgentRuntime(
            agent, graph, mcp, timeout_seconds=max(remaining(), 1e-3)
        )
        return await runtime.run(task.strip())
    except AgentTimeoutError:
        raise
    except asyncio.TimeoutError as exc:
        raise AgentTimeoutError(f"Agent run exceeded the {timeout:g}s timeout") from exc
    finally:
        await mcp.disconnect()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = asyncio.run(
            run(
                args.workspace,
                model=args.model,
                max_steps=args.max_steps,
                timeout=args.timeout,
                task=args.task,
                auto_approve=args.yes,
            )
        )
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
