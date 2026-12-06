"""Keeps each patient's conversation between messages, in memory."""

import threading
import uuid

from clinic_assistant.llm import Message

MAX_HISTORY_MESSAGES = 40


class ConversationStore:
    """Conversation histories keyed by conversation id. Safe to share between request threads.

    Histories are trimmed to the most recent messages so the prompt stays small. Trimming
    always restarts at a patient message, so a tool result is never kept without its call.
    """

    def __init__(self, max_messages: int = MAX_HISTORY_MESSAGES) -> None:
        """Create an empty store keeping at most `max_messages` per conversation."""
        self._histories: dict[str, list[Message]] = {}
        self._max_messages = max_messages
        self._lock = threading.Lock()

    def new_conversation(self) -> str:
        """Start a conversation and return its id."""
        conversation_id = uuid.uuid4().hex
        with self._lock:
            self._histories[conversation_id] = []
        return conversation_id

    def history(self, conversation_id: str) -> list[Message] | None:
        """Return a copy of the conversation's messages, or None if the id is unknown."""
        with self._lock:
            history = self._histories.get(conversation_id)
            return list(history) if history is not None else None

    def save(self, conversation_id: str, history: list[Message]) -> None:
        """Store the conversation's messages, keeping only the most recent ones."""
        with self._lock:
            self._histories[conversation_id] = trim_history(history, self._max_messages)


def trim_history(history: list[Message], max_messages: int) -> list[Message]:
    """Keep at most `max_messages`, starting at a patient message."""
    recent = history[-max_messages:]
    first_patient_message = next(
        (index for index, message in enumerate(recent) if message["role"] == "user"), len(recent)
    )
    return recent[first_patient_message:]
