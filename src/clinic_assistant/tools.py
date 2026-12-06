"""The tools the agent may call, with their JSON schemas and handlers.

Each handler turns the model's arguments into a call to `BookingService` and returns
plain data. `run_tool` turns any failure into an error message the model can read and
explain to the patient, so a bad tool call never crashes the conversation.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from clinic_assistant.booking import BookingService
from clinic_assistant.clinic import Clinic
from clinic_assistant.errors import BookingError
from clinic_assistant.repository import Appointment

Arguments = dict[str, Any]


@dataclass(frozen=True)
class Tool:
    """A function the agent can call.

    Attributes:
        name: Name the model uses to call the tool.
        description: When and why to use it; the model reads this.
        parameters: JSON schema of the arguments.
        handler: Runs the tool and returns JSON-serialisable data.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[Arguments], Any]

    def schema(self) -> dict[str, Any]:
        """Return the tool in the function-calling format used by Ollama and OpenAI."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def build_tools(booking: BookingService, clinic: Clinic) -> dict[str, Tool]:
    """Create every tool, wired to the booking service, keyed by name."""
    tools = (
        Tool(
            name="list_services",
            description="List the clinic's services with their id, names, duration and doctors.",
            parameters=_object_schema({}),
            handler=lambda arguments: _services(clinic),
        ),
        Tool(
            name="find_available_slots",
            description=(
                "Find free start times for a service on one day. Always call this before "
                "offering times; never invent them."
            ),
            parameters=_object_schema(
                {
                    "service_id": _string("Service id from list_services"),
                    "date": _string("Day in YYYY-MM-DD format"),
                    "doctor_id": _string("Optional doctor id, only if the patient asks for one"),
                },
                required=("service_id", "date"),
            ),
            handler=lambda arguments: _available_slots(booking, clinic, arguments),
        ),
        Tool(
            name="book_appointment",
            description=(
                "Book an appointment. Only call after the patient has confirmed service, "
                "date, time, full name and phone number."
            ),
            parameters=_object_schema(
                {
                    "patient_name": _string("Patient's full name"),
                    "patient_phone": _string("Patient's phone number"),
                    "service_id": _string("Service id"),
                    "start_at": _string("Start time in YYYY-MM-DDTHH:MM format"),
                    "doctor_id": _string("Optional doctor id"),
                },
                required=("patient_name", "patient_phone", "service_id", "start_at"),
            ),
            handler=lambda arguments: _book(booking, clinic, arguments),
        ),
        Tool(
            name="find_my_appointments",
            description="List a patient's upcoming appointments, found by phone number.",
            parameters=_object_schema(
                {"patient_phone": _string("Patient's phone number")}, required=("patient_phone",)
            ),
            handler=lambda arguments: [
                _appointment_summary(appointment, clinic)
                for appointment in booking.upcoming_appointments(arguments["patient_phone"])
            ],
        ),
        Tool(
            name="cancel_appointment",
            description=(
                "Cancel an upcoming appointment. Needs its id (from find_my_appointments) and "
                "the phone number it was booked with. Confirm with the patient first."
            ),
            parameters=_object_schema(
                {
                    "appointment_id": {"type": "integer", "description": "Appointment id"},
                    "patient_phone": _string("Phone number used for the booking"),
                },
                required=("appointment_id", "patient_phone"),
            ),
            handler=lambda arguments: {
                "cancelled": _appointment_summary(
                    booking.cancel(int(arguments["appointment_id"]), arguments["patient_phone"]),
                    clinic,
                )
            },
        ),
        Tool(
            name="hand_over_to_staff",
            description=(
                "Ask a person from the clinic to contact the patient. Use for medical questions, "
                "prices, insurance, complaints, or anything you cannot handle."
            ),
            parameters=_object_schema(
                {
                    "reason": _string("Short summary of what the patient needs"),
                    "patient_phone": _string("Phone number to call back, if known"),
                },
                required=("reason",),
            ),
            handler=lambda arguments: {
                "handover_id": booking.hand_over_to_staff(
                    arguments["reason"], arguments.get("patient_phone") or None
                ).id
            },
        ),
    )
    return {tool.name: tool for tool in tools}


def run_tool(tools: dict[str, Tool], name: str, arguments: Arguments) -> str:
    """Run one tool call and return its result as JSON text for the model.

    Unknown tools, wrong arguments and booking rule violations are returned as
    `{"error": ...}` so the model can correct itself or explain the problem.
    """
    tool = tools.get(name)
    if tool is None:
        return _error(f"Unknown tool '{name}'. Available tools: {', '.join(tools)}.")
    try:
        return json.dumps(tool.handler(arguments), ensure_ascii=False, default=str)
    except BookingError as error:
        return _error(str(error))
    except (KeyError, TypeError, ValueError) as error:
        return _error(f"Invalid arguments for {name}: {error}")


def _services(clinic: Clinic) -> list[dict[str, Any]]:
    return [
        {
            "id": service.id,
            "name_es": service.name_es,
            "name_en": service.name_en,
            "duration_minutes": service.duration_minutes,
            "doctors": [clinic.doctors[doctor_id].name for doctor_id in service.doctor_ids],
        }
        for service in clinic.services.values()
    ]


def _available_slots(booking: BookingService, clinic: Clinic, arguments: Arguments) -> dict:
    day = date.fromisoformat(arguments["date"])
    slots = booking.available_slots(
        arguments["service_id"], day, arguments.get("doctor_id") or None
    )
    return {
        "date": day.isoformat(),
        "free_slots": [
            {
                "start_at": f"{slot.start:%Y-%m-%dT%H:%M}",
                "doctor": clinic.doctors[slot.doctor_id].name,
            }
            for slot in slots
        ],
    }


def _book(booking: BookingService, clinic: Clinic, arguments: Arguments) -> dict:
    appointment = booking.book(
        patient_name=arguments["patient_name"],
        patient_phone=arguments["patient_phone"],
        service_id=arguments["service_id"],
        start_at=datetime.fromisoformat(arguments["start_at"]),
        doctor_id=arguments.get("doctor_id") or None,
    )
    return {"booked": _appointment_summary(appointment, clinic)}


def _appointment_summary(appointment: Appointment, clinic: Clinic) -> dict[str, Any]:
    service = clinic.services[appointment.service_id]
    return {
        "appointment_id": appointment.id,
        "service": service.name_es,
        "service_en": service.name_en,
        "doctor": clinic.doctors[appointment.doctor_id].name,
        "start_at": f"{appointment.start_at:%Y-%m-%dT%H:%M}",
        "patient_name": appointment.patient_name,
    }


def _object_schema(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


def _string(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


def _error(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)
