"""Tests for the agent loop, using a scripted model instead of a real LLM."""

import json

import pytest

from clinic_assistant.agent import FALLBACK_REPLY, BookingAgent
from clinic_assistant.conversations import trim_history
from clinic_assistant.llm import ModelReply, ToolCall
from conftest import NOW, ScriptedChatModel

SLOTS_CALL = ToolCall("find_available_slots", {"service_id": "checkup", "date": "2027-01-12"})


@pytest.fixture
def make_agent(tools, clinic):
    def build(*replies: ModelReply, max_tool_rounds: int = 5):
        model = ScriptedChatModel(list(replies))
        agent = BookingAgent(model, tools, clinic, now=lambda: NOW, max_tool_rounds=max_tool_rounds)
        return agent, model

    return build


def test_agent_answers_directly_when_no_tool_is_needed(make_agent):
    agent, _ = make_agent(ModelReply("¡Hola! ¿En qué puedo ayudarte?"))

    turn = agent.reply([], "Hola")

    assert turn.reply == "¡Hola! ¿En qué puedo ayudarte?"
    assert turn.tools_used == ()


def test_agent_runs_the_tool_and_shows_the_result_to_the_model(make_agent):
    agent, model = make_agent(
        ModelReply("", (SLOTS_CALL,)), ModelReply("Tengo hueco el martes a las 9:00.")
    )

    turn = agent.reply([], "¿Tenéis hueco el martes para una revisión?")

    tool_message = model.received[1][-1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"])["free_slots"][0]["start_at"] == "2027-01-12T09:00"
    assert turn.tools_used == ("find_available_slots",)
    assert turn.reply == "Tengo hueco el martes a las 9:00."


def test_system_prompt_gives_the_model_today_s_date(make_agent):
    agent, model = make_agent(ModelReply("Hola"))

    agent.reply([], "Hola")

    system_prompt = model.received[0][0]
    assert system_prompt["role"] == "system"
    assert "Monday, 2027-01-11" in system_prompt["content"]


def test_history_from_earlier_turns_is_sent_to_the_model(make_agent):
    agent, model = make_agent(ModelReply("Primera respuesta"), ModelReply("Segunda respuesta"))

    first = agent.reply([], "Quiero una cita")
    agent.reply(first.history, "Para el martes")

    sent_roles = [message["role"] for message in model.received[1]]
    assert sent_roles == ["system", "user", "assistant", "user"]


def test_agent_stops_a_model_that_keeps_calling_tools(make_agent):
    agent, _ = make_agent(*[ModelReply("", (SLOTS_CALL,))] * 3, max_tool_rounds=3)

    turn = agent.reply([], "Hola")

    assert turn.reply == FALLBACK_REPLY


def test_empty_model_answer_falls_back_to_a_safe_reply(make_agent):
    agent, _ = make_agent(ModelReply(""))

    assert agent.reply([], "Hola").reply == FALLBACK_REPLY


def test_trimmed_history_always_starts_with_a_patient_message():
    history = [
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "", "tool_calls": []},
        {"role": "tool", "content": "{}"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "3"},
        {"role": "assistant", "content": "4"},
    ]

    trimmed = trim_history(history, max_messages=4)

    assert trimmed == history[-2:]
