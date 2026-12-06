"""Tests for the HTTP API and the web chat page."""

import httpx
import pytest
from fastapi.testclient import TestClient

from clinic_assistant.agent import BookingAgent
from clinic_assistant.api import create_app
from clinic_assistant.conversations import ConversationStore
from clinic_assistant.llm import ModelReply
from conftest import NOW, ScriptedChatModel

STAFF_KEY = "test-staff-key"


@pytest.fixture
def model():
    return ScriptedChatModel([ModelReply("Respuesta 1"), ModelReply("Respuesta 2")])


@pytest.fixture
def make_client(model, tools, clinic, booking):
    def build(staff_key: str = STAFF_KEY) -> TestClient:
        agent = BookingAgent(model, tools, clinic, now=lambda: NOW)
        return TestClient(create_app(agent, ConversationStore(), booking, staff_key))

    return build


def test_chat_page_is_served(make_client):
    response = make_client().get("/")

    assert response.status_code == 200
    assert "Clínica Dental Demo" in response.text


def test_chat_starts_a_conversation_and_keeps_its_history(make_client, model):
    client = make_client()

    first = client.post("/api/chat", json={"message": "Hola"}).json()
    second = client.post(
        "/api/chat", json={"message": "Quiero cita", "conversation_id": first["conversation_id"]}
    ).json()

    assert (first["reply"], second["reply"]) == ("Respuesta 1", "Respuesta 2")
    assert second["conversation_id"] == first["conversation_id"]
    assert [message["content"] for message in model.received[1][1:]] == [
        "Hola",
        "Respuesta 1",
        "Quiero cita",
    ]


def test_unknown_conversation_id_starts_a_new_conversation(make_client):
    response = make_client().post("/api/chat", json={"message": "Hola", "conversation_id": "nope"})

    assert response.json()["conversation_id"] != "nope"


def test_unreachable_model_returns_a_clear_503(tools, clinic, booking):
    class OfflineModel:
        def chat(self, messages, tools):
            raise httpx.ConnectError("connection refused")

    agent = BookingAgent(OfflineModel(), tools, clinic, now=lambda: NOW)
    client = TestClient(create_app(agent, ConversationStore(), booking, STAFF_KEY))

    response = client.post("/api/chat", json={"message": "Hola"})

    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


@pytest.mark.parametrize("message", ["", "x" * 1001])
def test_empty_or_very_long_messages_are_rejected(make_client, message):
    assert make_client().post("/api/chat", json={"message": message}).status_code == 422


@pytest.mark.parametrize(
    ("configured_key", "sent_key", "expected_status"),
    [(STAFF_KEY, STAFF_KEY, 200), (STAFF_KEY, "wrong", 401), ("", "", 503)],
)
def test_staff_endpoints_need_the_staff_key(make_client, configured_key, sent_key, expected_status):
    client = make_client(staff_key=configured_key)

    for path in ("/api/staff/appointments", "/api/staff/handovers"):
        assert client.get(path, headers={"X-Staff-Key": sent_key}).status_code == expected_status
