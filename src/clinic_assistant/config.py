"""Settings read from environment variables, with defaults for a local run."""

import os
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Settings:
    """Everything that changes between environments.

    Attributes:
        clinic_config_path: JSON file with the clinic's services, doctors and hours.
        database_path: SQLite file for appointments.
        timezone: The clinic's time zone; all appointment times are local to it.
        ollama_url: Where Ollama listens.
        ollama_model: A model with tool calling, e.g. qwen2.5:7b.
        staff_api_key: Key for the staff endpoints; they are disabled when empty.
    """

    clinic_config_path: str = "config/clinic.json"
    database_path: str = "clinic.db"
    timezone: str = "Europe/Madrid"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    staff_api_key: str = ""

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read settings from CLINIC_* and OLLAMA_* environment variables."""
        defaults = cls()
        return cls(
            clinic_config_path=os.getenv("CLINIC_CONFIG_PATH", defaults.clinic_config_path),
            database_path=os.getenv("CLINIC_DATABASE_PATH", defaults.database_path),
            timezone=os.getenv("CLINIC_TIMEZONE", defaults.timezone),
            ollama_url=os.getenv("OLLAMA_URL", defaults.ollama_url),
            ollama_model=os.getenv("OLLAMA_MODEL", defaults.ollama_model),
            staff_api_key=os.getenv("CLINIC_STAFF_API_KEY", defaults.staff_api_key),
        )

    def local_now(self) -> datetime:
        """Return the clinic's current local time, without time-zone info, to the minute."""
        now = datetime.now(ZoneInfo(self.timezone))
        return now.replace(tzinfo=None, second=0, microsecond=0)
