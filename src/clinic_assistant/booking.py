"""Booking rules: free slots, booking, finding and cancelling appointments.

Every rule is enforced here, never left to the language model: the agent can only
propose; this module decides.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from clinic_assistant.clinic import Clinic, Service
from clinic_assistant.errors import (
    AppointmentNotFoundError,
    InvalidPatientDetailsError,
    SlotUnavailableError,
)
from clinic_assistant.repository import Appointment, ClinicRepository, Handover
from clinic_assistant.scheduling import Interval, candidate_starts, is_free

PHONE_PATTERN = re.compile(r"^\+?\d{9,15}$")
DEFAULT_SLOT_LIMIT = 8
MAX_DAYS_AHEAD = 90


@dataclass(frozen=True)
class Slot:
    """A free start time and the doctor who would take it."""

    start: datetime
    doctor_id: str


class BookingService:
    """Applies the clinic's booking rules on top of the repository."""

    def __init__(
        self, clinic: Clinic, repository: ClinicRepository, now: Callable[[], datetime]
    ) -> None:
        """Create the service.

        Args:
            clinic: Services, doctors and opening hours.
            repository: Where appointments are stored.
            now: Returns the current local time of the clinic (injected so tests control time).
        """
        self._clinic = clinic
        self._repository = repository
        self._now = now

    def available_slots(
        self,
        service_id: str,
        day: date,
        doctor_id: str | None = None,
        limit: int = DEFAULT_SLOT_LIMIT,
    ) -> list[Slot]:
        """Return up to `limit` free start times for a service on one day, earliest first."""
        service = self._clinic.service(service_id)
        doctor_ids = self._clinic.doctors_for(service, doctor_id)
        busy_by_doctor = {
            doctor: self._repository.busy_intervals(doctor, day) for doctor in doctor_ids
        }
        slots = (
            self._slot_at(start, service, busy_by_doctor)
            for start in self._future_starts(service, day)
        )
        return [slot for slot in slots if slot is not None][:limit]

    def book(
        self,
        patient_name: str,
        patient_phone: str,
        service_id: str,
        start_at: datetime,
        doctor_id: str | None = None,
    ) -> Appointment:
        """Book an appointment after checking the patient details and that the slot is free.

        Raises:
            InvalidPatientDetailsError: Missing name or malformed phone number.
            SlotUnavailableError: The time is in the past, outside opening hours or taken.
        """
        name = _clean_name(patient_name)
        phone = normalise_phone(patient_phone)
        service = self._clinic.service(service_id)
        doctor_ids = self._clinic.doctors_for(service, doctor_id)
        if start_at not in self._future_starts(service, start_at.date()):
            raise SlotUnavailableError(
                f"{start_at:%Y-%m-%d %H:%M} is not a bookable time for this service. "
                "Use find_available_slots to get valid times."
            )
        busy_by_doctor = {
            doctor: self._repository.busy_intervals(doctor, start_at.date())
            for doctor in doctor_ids
        }
        slot = self._slot_at(start_at, service, busy_by_doctor)
        if slot is None:
            raise SlotUnavailableError(f"{start_at:%Y-%m-%d %H:%M} has just been taken.")
        return self._repository.add_appointment(
            name, phone, service.id, slot.doctor_id, _interval(start_at, service), self._now()
        )

    def upcoming_appointments(self, patient_phone: str) -> list[Appointment]:
        """Return the patient's future booked appointments."""
        return self._repository.upcoming_appointments(self._now(), normalise_phone(patient_phone))

    def all_upcoming_appointments(self) -> list[Appointment]:
        """Return every future booked appointment, for clinic staff."""
        return self._repository.upcoming_appointments(self._now())

    def cancel(self, appointment_id: int, patient_phone: str) -> Appointment:
        """Cancel a future appointment, only if it belongs to this phone number.

        Raises:
            AppointmentNotFoundError: No future booked appointment matches id and phone.
        """
        phone = normalise_phone(patient_phone)
        appointment = self._repository.get_appointment(appointment_id)
        if appointment is None or not self._is_cancellable_by(appointment, phone):
            raise AppointmentNotFoundError(
                f"No upcoming appointment {appointment_id} for this phone number."
            )
        self._repository.cancel_appointment(appointment_id)
        return appointment

    def hand_over_to_staff(self, reason: str, patient_phone: str | None = None) -> Handover:
        """Record that a person from the clinic must contact the patient."""
        phone = normalise_phone(patient_phone) if patient_phone else None
        return self._repository.add_handover(reason.strip(), phone, self._now())

    def list_handovers(self) -> list[Handover]:
        """Return every hand-over request, newest first, for clinic staff."""
        return self._repository.list_handovers()

    def _future_starts(self, service: Service, day: date) -> list[datetime]:
        now = self._now()
        if day > now.date() + timedelta(days=MAX_DAYS_AHEAD):
            return []
        starts = candidate_starts(
            day,
            self._clinic.opening_periods(day),
            timedelta(minutes=service.duration_minutes),
            timedelta(minutes=self._clinic.slot_step_minutes),
        )
        return [start for start in starts if start > now]

    def _is_cancellable_by(self, appointment: Appointment, phone: str) -> bool:
        return (
            appointment.patient_phone == phone
            and appointment.status == "booked"
            and appointment.start_at > self._now()
        )

    @staticmethod
    def _slot_at(
        start: datetime, service: Service, busy_by_doctor: dict[str, list[Interval]]
    ) -> Slot | None:
        candidate = _interval(start, service)
        free_doctor = next(
            (doctor for doctor, busy in busy_by_doctor.items() if is_free(candidate, busy)), None
        )
        return Slot(start, free_doctor) if free_doctor else None


def normalise_phone(phone: str) -> str:
    """Remove spaces, dashes, dots and brackets, and check what remains looks like a phone number.

    Raises:
        InvalidPatientDetailsError: The number does not have 9 to 15 digits.
    """
    cleaned = re.sub(r"[\s\-().]", "", phone or "")
    if not PHONE_PATTERN.match(cleaned):
        raise InvalidPatientDetailsError("Please give a valid phone number (9 to 15 digits).")
    return cleaned


def _clean_name(name: str) -> str:
    cleaned = " ".join((name or "").split())
    if len(cleaned) < 2:
        raise InvalidPatientDetailsError("Please give the patient's full name.")
    return cleaned


def _interval(start: datetime, service: Service) -> Interval:
    return Interval(start, start + timedelta(minutes=service.duration_minutes))
