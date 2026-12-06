"""The language model behind the agent. Any model with tool calling fits the `ChatModel` protocol."""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """The model asking to run one tool with these arguments."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelReply:
    """What the model answered: text for the patient, tool calls, or both."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()


class ChatModel(Protocol):
    """A chat model that can call tools."""

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelReply:
        """Send the conversation and the available tools; return the model's next step."""


@dataclass(frozen=True)
class OllamaChatModel:
    """A local model served by Ollama (https://ollama.com), called through its REST API.

    Attributes:
        base_url: Where Ollama listens, e.g. http://localhost:11434.
        model: A model that supports tools, e.g. qwen2.5:7b or llama3.1:8b.
        timeout_seconds: How long to wait for one answer.
        temperature: Low values keep answers consistent.
    """

    base_url: str
    model: str
    timeout_seconds: float = 120.0
    temperature: float = 0.1
    keep_alive: str = field(default="10m")

    def chat(self, messages: list[Message], tools: list[dict[str, Any]]) -> ModelReply:
        """Call Ollama's /api/chat endpoint once, without streaming."""
        response = httpx.post(
            f"{self.base_url.rstrip('/')}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "keep_alive": self.keep_alive,
                "options": {"temperature": self.temperature},
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        return parse_ollama_message(response.json()["message"])


def parse_ollama_message(message: Message) -> ModelReply:
    """Turn an Ollama assistant message into a `ModelReply`.

    Tool arguments may arrive as an object or as JSON text, depending on the model.
    """
    tool_calls = tuple(
        ToolCall(
            name=call["function"]["name"], arguments=_as_dict(call["function"].get("arguments"))
        )
        for call in message.get("tool_calls") or []
    )
    return ModelReply(content=(message.get("content") or "").strip(), tool_calls=tool_calls)


def _as_dict(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        return json.loads(arguments or "{}")
    return dict(arguments or {})
