"""Shared fixtures: the demo clinic, a fixed clock, an in-memory database and a scripted model."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pytest

from clinic_assistant.booking import BookingService
from clinic_assistant.clinic import Clinic, load_clinic
from clinic_assistant.llm import Message, ModelReply
from clinic_assistant.repository import ClinicRepository
from clinic_assistant.tools import Tool, build_tools

CLINIC_CONFIG = Path(__file__).parents[1] / "config" / "clinic.json"

# Monday 11 January 2027, 10:00 in the clinic.
NOW = datetime(2027, 1, 11, 10, 0)
TUESDAY = NOW.date().replace(day=12)
PHONE = "+34 600 11 22 33"


@dataclass
class ScriptedChatModel:
    """A fake model that returns prepared replies in order and records what it was sent."""

    replies: list[ModelReply]
    received: list[list[Message]] = field(default_factory=list)

    def chat(self, messages: list[Message], tools: list[dict]) -> ModelReply:
        self.received.append(list(messages))
        return self.replies.pop(0)


@pytest.fixture
def clinic() -> Clinic:
    return load_clinic(CLINIC_CONFIG)


@pytest.fixture
def booking(clinic: Clinic) -> BookingService:
    return BookingService(clinic, ClinicRepository(":memory:"), now=lambda: NOW)


@pytest.fixture
def tools(booking: BookingService, clinic: Clinic) -> dict[str, Tool]:
    return build_tools(booking, clinic)
