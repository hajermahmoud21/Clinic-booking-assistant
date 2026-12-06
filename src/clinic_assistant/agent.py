"""The booking agent: lets the model think, call tools, read their results and answer the patient."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from clinic_assistant.clinic import Clinic
from clinic_assistant.llm import ChatModel, Message, ModelReply, ToolCall
from clinic_assistant.prompts import build_system_prompt
from clinic_assistant.tools import Tool, run_tool

MAX_TOOL_ROUNDS = 5

FALLBACK_REPLY = (
    "Lo siento, no he podido completar tu solicitud. ¿Puedes intentarlo de nuevo o llamar a la "
    "clínica? / Sorry, I could not complete your request. Please try again or call the clinic."
)


@dataclass(frozen=True)
class AgentTurn:
    """The result of one patient message.

    Attributes:
        reply: Text to show the patient.
        history: The whole conversation so far (without the system prompt), to store for next turn.
        tools_used: Names of the tools called during this turn, for logging and tests.
    """

    reply: str
    history: list[Message]
    tools_used: tuple[str, ...]


@dataclass(frozen=True)
class BookingAgent:
    """Runs the model in a loop: answer, or call tools and look at their results first.

    The loop stops when the model answers without calling a tool, or after
    `max_tool_rounds` rounds so a confused model can never loop forever.
    """

    model: ChatModel
    tools: dict[str, Tool]
    clinic: Clinic
    now: Callable[[], datetime]
    max_tool_rounds: int = MAX_TOOL_ROUNDS

    def reply(self, history: list[Message], patient_message: str) -> AgentTurn:
        """Answer one patient message, given the earlier messages of the conversation."""
        conversation = [*history, {"role": "user", "content": patient_message}]
        tool_schemas = [tool.schema() for tool in self.tools.values()]
        tools_used: list[str] = []
        for _ in range(self.max_tool_rounds):
            answer = self.model.chat(self._with_system_prompt(conversation), tool_schemas)
            conversation.append(_assistant_message(answer))
            if not answer.tool_calls:
                return AgentTurn(answer.content or FALLBACK_REPLY, conversation, tuple(tools_used))
            conversation.extend(self._run_tool_calls(answer.tool_calls))
            tools_used.extend(call.name for call in answer.tool_calls)
        conversation.append({"role": "assistant", "content": FALLBACK_REPLY})
        return AgentTurn(FALLBACK_REPLY, conversation, tuple(tools_used))

    def _with_system_prompt(self, conversation: list[Message]) -> list[Message]:
        system = {"role": "system", "content": build_system_prompt(self.clinic, self.now())}
        return [system, *conversation]

    def _run_tool_calls(self, tool_calls: tuple[ToolCall, ...]) -> list[Message]:
        return [
            {
                "role": "tool",
                "tool_name": call.name,
                "content": run_tool(self.tools, call.name, call.arguments),
            }
            for call in tool_calls
        ]


def _assistant_message(answer: ModelReply) -> Message:
    message: Message = {"role": "assistant", "content": answer.content}
    if answer.tool_calls:
        message["tool_calls"] = [
            {"function": {"name": call.name, "arguments": call.arguments}}
            for call in answer.tool_calls
        ]
    return message
