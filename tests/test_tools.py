"""Tests for the agent tools and how their errors reach the model."""

import json

import pytest

from clinic_assistant.llm import parse_ollama_message
from clinic_assistant.tools import run_tool
from conftest import PHONE, TUESDAY


def call(tools, name, **arguments):
    return json.loads(run_tool(tools, name, arguments))


def test_every_tool_has_a_valid_function_schema(tools):
    for tool in tools.values():
        schema = tool.schema()["function"]
        assert schema["name"] == tool.name
        assert set(schema["parameters"]["required"]) <= set(schema["parameters"]["properties"])


def test_list_services_returns_the_catalogue(tools):
    services = call(tools, "list_services")

    assert {service["id"] for service in services} >= {"checkup", "cleaning", "filling"}


def test_find_available_slots_returns_times_and_doctors(tools):
    result = call(tools, "find_available_slots", service_id="checkup", date=TUESDAY.isoformat())

    assert result["free_slots"][0] == {
        "start_at": "2027-01-12T09:00",
        "doctor": "Dra. Laura García",
    }


def test_booked_appointment_can_be_found_and_cancelled(tools):
    booked = call(
        tools,
        "book_appointment",
        patient_name="Ana Pérez",
        patient_phone=PHONE,
        service_id="checkup",
        start_at="2027-01-12T09:00",
    )["booked"]

    found = call(tools, "find_my_appointments", patient_phone=PHONE)
    cancelled = call(
        tools, "cancel_appointment", appointment_id=booked["appointment_id"], patient_phone=PHONE
    )

    assert found[0]["appointment_id"] == booked["appointment_id"]
    assert cancelled["cancelled"]["start_at"] == "2027-01-12T09:00"


@pytest.mark.parametrize(
    ("name", "arguments", "error_part"),
    [
        ("unknown_tool", {}, "Unknown tool"),
        (
            "find_available_slots",
            {"service_id": "checkup", "date": "next tuesday"},
            "Invalid arguments",
        ),
        ("find_available_slots", {"date": "2027-01-12"}, "Invalid arguments"),
        (
            "find_available_slots",
            {"service_id": "massage", "date": "2027-01-12"},
            "Unknown service",
        ),
        (
            "book_appointment",
            {
                "patient_name": "Ana",
                "patient_phone": PHONE,
                "service_id": "checkup",
                "start_at": "2027-01-12T09:07",
            },
            "not a bookable time",
        ),
    ],
)
def test_failures_are_returned_to_the_model_as_errors(tools, name, arguments, error_part):
    result = call(tools, name, **arguments)

    assert error_part in result["error"]


@pytest.mark.parametrize("arguments", [{"date": "2027-01-12"}, '{"date": "2027-01-12"}'])
def test_ollama_tool_arguments_are_read_as_object_or_text(arguments):
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "find_available_slots", "arguments": arguments}}],
    }

    reply = parse_ollama_message(message)

    assert reply.tool_calls[0].arguments == {"date": "2027-01-12"}
