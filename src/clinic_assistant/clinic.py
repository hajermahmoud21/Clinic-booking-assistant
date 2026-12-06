"""The clinic catalogue: services, doctors and opening hours, loaded from a JSON file.

Adapting the assistant to a new clinic means editing that file, not the code.
"""

import json
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path

from clinic_assistant.errors import UnknownDoctorError, UnknownServiceError

WEEKDAY_NAMES: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


@dataclass(frozen=True)
class TimeRange:
    """An opening period within one day, e.g. 09:00 to 14:00."""

    start: time
    end: time


@dataclass(frozen=True)
class Doctor:
    """A professional who can be booked."""

    id: str
    name: str


@dataclass(frozen=True)
class Service:
    """A bookable treatment, its length and the doctors who perform it."""

    id: str
    name_es: str
    name_en: str
    duration_minutes: int
    doctor_ids: tuple[str, ...]


@dataclass(frozen=True)
class Clinic:
    """Everything the assistant needs to know about one clinic."""

    name: str
    slot_step_minutes: int
    opening_hours: dict[str, tuple[TimeRange, ...]]
    doctors: dict[str, Doctor]
    services: dict[str, Service]

    def service(self, service_id: str) -> Service:
        """Return the service with this id, or raise `UnknownServiceError`."""
        if service_id not in self.services:
            raise UnknownServiceError(
                f"Unknown service '{service_id}'. Valid ids: {', '.join(self.services)}."
            )
        return self.services[service_id]

    def doctors_for(self, service: Service, doctor_id: str | None = None) -> tuple[str, ...]:
        """Return the doctors who can perform `service`, limited to `doctor_id` when given.

        Raises:
            UnknownDoctorError: `doctor_id` does not perform this service.
        """
        if doctor_id is None:
            return service.doctor_ids
        if doctor_id not in service.doctor_ids:
            raise UnknownDoctorError(
                f"Doctor '{doctor_id}' does not perform '{service.id}'. "
                f"Available: {', '.join(service.doctor_ids)}."
            )
        return (doctor_id,)

    def opening_periods(self, day: date) -> tuple[TimeRange, ...]:
        """Return the opening periods for the weekday of `day` (empty when closed)."""
        return self.opening_hours.get(WEEKDAY_NAMES[day.weekday()], ())


def load_clinic(path: str | Path) -> Clinic:
    """Read the clinic catalogue from a JSON file (see `config/clinic.json`)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Clinic(
        name=raw["name"],
        slot_step_minutes=raw["slot_step_minutes"],
        opening_hours={
            weekday: tuple(_time_range(start, end) for start, end in periods)
            for weekday, periods in raw["opening_hours"].items()
        },
        doctors={doctor["id"]: Doctor(**doctor) for doctor in raw["doctors"]},
        services={
            service["id"]: Service(**{**service, "doctor_ids": tuple(service["doctor_ids"])})
            for service in raw["services"]
        },
    )


def _time_range(start: str, end: str) -> TimeRange:
    return TimeRange(start=time.fromisoformat(start), end=time.fromisoformat(end))
