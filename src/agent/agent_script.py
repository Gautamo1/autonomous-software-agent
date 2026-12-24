"""LangGraph agent loop.

Phase 2 reliability changes:
- execute **all** tool calls returned in one LLM turn (not just the first);
- generate a unique tool-call id for every call (previously hardcoded ``call_0``);
- enforce a maximum number of LLM steps and an overall timeout;
- propagate ``ToolResult.is_error`` and tool exceptions as error ToolMessages
  so the model can recover instead of silently treating failures as facts;
- require approval for any tool that is not on the read-only allowlist.
"""
from __future__ import annotations

import asyncio
import inspect
import uuid
from typing import Annotated, Any, Awaitable, Callable, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent.config import DEFAULT_MAX_STEPS, DEFAULT_TIMEOUT_SECONDS
from agent.mcp_protocol import Tool, ToolResult
from agent.policy import is_risky_tool

ApprovalHandler = Callable[[str, dict[str, Any]], bool | Awaitable[bool]]

SYSTEM_PROMPT = (
    "You are a software-engineering assistant working inside the provided workspace "
    "using MCP tools. Read-only tools run automatically; mutating tools require user "
    "approval and may be denied. If a tool is denied or returns an error, explain it "
    "or choose a safe alternative instead of claiming success. After completing the "
    "requested operation, respond with a clear confirmation describing what changed. "
    "For example: The file `hello.txt` has been successfully updated."
)


class AgentTimeoutError(TimeoutError):
    """Raised when an agent run exceeds its configured overall timeout."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    tools: list[Tool]
    steps: int


class Agent:
    def __init__(
        self,
        llm,
        mcp_client,
        max_steps: int | None = None,
        approval_handler: ApprovalHandler | None = None,
    ):
        if max_steps is None:
            max_steps = DEFAULT_MAX_STEPS
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.llm = llm
        self.mcp_client = mcp_client
        self.max_steps = max_steps
        self.approval_handler = approval_handler

    async def llm_node(self, state: AgentState):
        steps = int(state.get("steps", 0))
        if steps >= self.max_steps:
            message = AIMessage(
                content=(
                    f"Stopped: reached the maximum of {self.max_steps} agent steps "
                    "without a final answer."
                )
            )
            return {"messages": [message]}

        # ``OllamaLLM.chat`` (and most test doubles) are synchronous; offload
        # them so the runtime's asyncio timeout can fire while Ollama hangs.
        chat = self.llm.chat
        if inspect.iscoroutinefunction(chat):
            response = await chat(
                messages=state["messages"],
                tools=state["tools"],
            )
        else:
            response = await asyncio.to_thread(
                chat,
                messages=state["messages"],
                tools=state["tools"],
            )
            if inspect.isawaitable(response):
                response = await response

        tool_calls = [
            {
                "name": call.name,
                "args": call.arguments,
                "id": f"call_{uuid.uuid4().hex}",
            }
            for call in (response.tool_calls or [])
        ]
        message = AIMessage(
            content=response.content or "",
            tool_calls=tool_calls,
        )
        return {"messages": [message], "steps": steps + 1}

    async def _is_approved(self, name: str, arguments: dict[str, Any]) -> bool:
        if not is_risky_tool(name):
            return True
        if self.approval_handler is None:
            return False
        decision = self.approval_handler(name, arguments)
        if inspect.isawaitable(decision):
            decision = await decision
        # Fail closed: only an explicit True/truthy approval boolean allows it.
        return decision is True

    async def tool_node(self, state: AgentState):
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", None) or []
        messages: list[ToolMessage] = []

        for tool_call in tool_calls:
            name = tool_call["name"]
            arguments = tool_call.get("args") or {}
            call_id = tool_call["id"]

            try:
                approved = await self._is_approved(name, arguments)
            except Exception:
                approved = False  # approval callback errors fail closed

            if not approved:
                messages.append(
                    ToolMessage(
                        content=(
                            f"Tool call '{name}' was denied: approval is required for "
                            "non-read-only tools."
                        ),
                        name=name,
                        tool_call_id=call_id,
                        status="error",
                    )
                )
                continue

            try:
                result = await self.mcp_client.call_tool(name=name, arguments=arguments)
                if not isinstance(result, ToolResult):
                    result = ToolResult(content=str(result), is_error=False)
                messages.append(
                    ToolMessage(
                        content=result.content or "",
                        name=name,
                        tool_call_id=call_id,
                        status="error" if result.is_error else "success",
                    )
                )
            except Exception as exc:
                messages.append(
                    ToolMessage(
                        content=f"Tool '{name}' raised an error: {type(exc).__name__}: {exc}",
                        name=name,
                        tool_call_id=call_id,
                        status="error",
                    )
                )

        return {"messages": messages}

    async def router(self, state: AgentState):
        latest_message = state["messages"][-1]
        if getattr(latest_message, "tool_calls", None):
            return "tool_node"
        return END


def build_agent_graph(agent: Agent):
    workflow = StateGraph(AgentState)
    workflow.add_node("llm_node", agent.llm_node)
    workflow.add_node("tool_node", agent.tool_node)
    workflow.add_edge(START, "llm_node")
    workflow.add_conditional_edges(
        "llm_node",
        agent.router,
        {
            "tool_node": "tool_node",
            END: END,
        },
    )
    workflow.add_edge("tool_node", "llm_node")
    return workflow.compile()


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return "" if content is None else str(content)


class AgentRuntime:
    def __init__(self, agent: Agent, graph, mcp, timeout_seconds: float | None = None):
        if timeout_seconds is None:
            timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive")
        self.agent = agent
        self.graph = graph
        self.mcp = mcp
        self.timeout_seconds = float(timeout_seconds)

    async def run(self, query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        try:
            return await asyncio.wait_for(
                self._run(query), timeout=self.timeout_seconds
            )
        except asyncio.TimeoutError as exc:
            raise AgentTimeoutError(
                f"Agent run exceeded the {self.timeout_seconds:g}s timeout"
            ) from exc

    async def _run(self, query: str) -> str:
        tools = await self.mcp.list_tools()
        state: AgentState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=query),
            ],
            "tools": tools,
            "steps": 0,
        }
        recursion_limit = max(25, 2 * self.agent.max_steps + 5)
        final_state = await self.graph.ainvoke(
            state, config={"recursion_limit": recursion_limit}
        )
        messages = final_state.get("messages") or []
        if not messages:
            return ""
        return _content_to_text(messages[-1].content)
