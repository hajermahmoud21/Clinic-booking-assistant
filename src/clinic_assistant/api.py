"""HTTP API and web chat page."""

import secrets
from dataclasses import asdict
from importlib.resources import files

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from clinic_assistant.agent import BookingAgent
from clinic_assistant.booking import BookingService
from clinic_assistant.conversations import ConversationStore

MAX_MESSAGE_LENGTH = 1000
MODEL_UNAVAILABLE = "The language model is not reachable. Check that Ollama is running."


class ChatRequest(BaseModel):
    """A patient message; leave `conversation_id` empty to start a new conversation."""

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    """The assistant's answer and the id to send with the next message."""

    conversation_id: str
    reply: str


def create_app(
    agent: BookingAgent,
    conversations: ConversationStore,
    booking: BookingService,
    staff_api_key: str,
) -> FastAPI:
    """Build the FastAPI app around ready-made components (so tests can pass fakes)."""
    app = FastAPI(title="Clinic Booking Assistant", version="0.1.0")
    require_staff = _staff_key_check(staff_api_key)
    chat_page = files("clinic_assistant").joinpath("web/index.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_chat() -> str:
        return chat_page

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        conversation_id = _known_or_new(conversations, request.conversation_id)
        try:
            turn = agent.reply(conversations.history(conversation_id), request.message.strip())
        except httpx.HTTPError as error:
            raise HTTPException(status_code=503, detail=MODEL_UNAVAILABLE) from error
        conversations.save(conversation_id, turn.history)
        return ChatResponse(conversation_id=conversation_id, reply=turn.reply)

    @app.get("/api/staff/appointments", dependencies=[Depends(require_staff)])
    def upcoming_appointments() -> list[dict]:
        return [asdict(appointment) for appointment in booking.all_upcoming_appointments()]

    @app.get("/api/staff/handovers", dependencies=[Depends(require_staff)])
    def handovers() -> list[dict]:
        return [asdict(handover) for handover in booking.list_handovers()]

    return app


def _known_or_new(conversations: ConversationStore, conversation_id: str | None) -> str:
    if conversation_id and conversations.history(conversation_id) is not None:
        return conversation_id
    return conversations.new_conversation()


def _staff_key_check(expected_key: str):
    def require_staff_key(x_staff_key: str = Header(default="")) -> None:
        if not expected_key:
            raise HTTPException(status_code=503, detail="Staff endpoints are disabled.")
        if not secrets.compare_digest(x_staff_key, expected_key):
            raise HTTPException(status_code=401, detail="Invalid staff key.")

    return require_staff_key
