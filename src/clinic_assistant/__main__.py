"""Start the assistant: `python -m clinic_assistant` then open http://localhost:8000."""

import os

import uvicorn
from fastapi import FastAPI

from clinic_assistant.agent import BookingAgent
from clinic_assistant.api import create_app
from clinic_assistant.booking import BookingService
from clinic_assistant.clinic import load_clinic
from clinic_assistant.config import Settings
from clinic_assistant.conversations import ConversationStore
from clinic_assistant.llm import OllamaChatModel
from clinic_assistant.repository import ClinicRepository
from clinic_assistant.tools import build_tools


def build_app(settings: Settings) -> FastAPI:
    """Wire the real components together from the settings."""
    clinic = load_clinic(settings.clinic_config_path)
    booking = BookingService(clinic, ClinicRepository(settings.database_path), settings.local_now)
    agent = BookingAgent(
        model=OllamaChatModel(base_url=settings.ollama_url, model=settings.ollama_model),
        tools=build_tools(booking, clinic),
        clinic=clinic,
        now=settings.local_now,
    )
    return create_app(agent, ConversationStore(), booking, settings.staff_api_key)


def main() -> None:
    """Run the web server."""
    uvicorn.run(
        build_app(Settings.from_environment()),
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )


if __name__ == "__main__":
    main()
