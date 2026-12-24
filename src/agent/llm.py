"""Ollama chat-model adapter implementing the minimal LLM interface."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage
from ollama import Client, chat
from pydantic import BaseModel, Field

from agent.mcp_protocol import Tool


class ToolCall(BaseModel):
    name: str
    arguments: Dict[str, Any]


class LLMResponse(BaseModel):
    content: Optional[str] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)


class LLM(ABC):
    @abstractmethod
    def chat(self, messages: list[BaseMessage], tools: list[Tool]):
        pass


class OllamaLLM(LLM):
    def __init__(self, model_name: str, timeout: float | None = None):
        super().__init__()
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        self.model_name = model_name
        self.timeout = float(timeout) if timeout is not None else None
        # When a timeout is configured, use a dedicated client whose HTTP
        # timeout bounds each blocking Ollama request (the module-level
        # ``chat`` helper otherwise uses the library default).
        self._client = Client(timeout=self.timeout) if self.timeout is not None else None

    def create_tool(self, tool: Tool) -> dict:
        schema_data = dict(tool.input_schema or {})
        params = {
            "type": "object",
            "properties": schema_data.get("properties", {}),
            "required": schema_data.get("required", []),
        }
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": params,
            },
        }

    def create_tools(self, tools: List[Tool]) -> list[dict]:
        return [self.create_tool(tool=tool) for tool in tools]

    def serialize_message(self, message: BaseMessage) -> dict:
        role_map = {
            "human": "user",
            "ai": "assistant",
            "tool": "tool",
            "system": "system",
        }
        serialized = {
            "role": role_map[message.type],
            "content": message.content or "",
        }

        if message.type == "ai" and getattr(message, "tool_calls", None):
            serialized["tool_calls"] = [
                {
                    "function": {
                        "name": tool_call["name"],
                        "arguments": tool_call["args"],
                    }
                }
                for tool_call in message.tool_calls
            ]
        elif message.type == "tool" and getattr(message, "name", None):
            serialized["tool_name"] = message.name
        return serialized

    def chat(self, messages: list[BaseMessage], tools: List[Tool]) -> LLMResponse:
        tool_definitions = self.create_tools(tools)
        ollama_messages = [self.serialize_message(message) for message in messages]

        request = {
            "model": self.model_name,
            "messages": ollama_messages,
            "tools": tool_definitions,
            "options": {"temperature": 0},
        }
        if self._client is not None:
            response = self._client.chat(**request)
        else:
            response = chat(**request)

        tool_calls: List[ToolCall] = []
        native_tool_calls = getattr(response.message, "tool_calls", None) or []
        for native_call in native_tool_calls:
            tool_calls.append(
                ToolCall(
                    name=native_call.function.name,
                    arguments=native_call.function.arguments or {},
                )
            )

        return LLMResponse(
            content=response.message.content,
            tool_calls=tool_calls,
        )
