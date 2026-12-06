"""SQLite storage for appointments and hand-over requests to clinic staff."""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from clinic_assistant.scheduling import Interval

BOOKED = "booked"
CANCELLED = "cancelled"

SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_name TEXT NOT NULL,
    patient_phone TEXT NOT NULL,
    service_id TEXT NOT NULL,
    doctor_id TEXT NOT NULL,
    start_at TEXT NOT NULL,
    end_at TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_appointments_doctor_start ON appointments (doctor_id, start_at);
CREATE INDEX IF NOT EXISTS idx_appointments_phone ON appointments (patient_phone);
CREATE TABLE IF NOT EXISTS handovers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reason TEXT NOT NULL,
    patient_phone TEXT,
    created_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Appointment:
    """One appointment as stored in the database."""

    id: int
    patient_name: str
    patient_phone: str
    service_id: str
    doctor_id: str
    start_at: datetime
    end_at: datetime
    status: str


@dataclass(frozen=True)
class Handover:
    """A request for a person from the clinic to take over the conversation."""

    id: int
    reason: str
    patient_phone: str | None
    created_at: datetime


class ClinicRepository:
    """Reads and writes appointments and hand-overs. Safe to share between request threads."""

    def __init__(self, database_path: str) -> None:
        """Open (or create) the database at `database_path`; use ":memory:" for tests."""
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._connection:
            self._connection.executescript(SCHEMA)

    def add_appointment(
        self,
        patient_name: str,
        patient_phone: str,
        service_id: str,
        doctor_id: str,
        slot: Interval,
        created_at: datetime,
    ) -> Appointment:
        """Store a new booked appointment and return it with its id."""
        values = (
            patient_name,
            patient_phone,
            service_id,
            doctor_id,
            slot.start.isoformat(),
            slot.end.isoformat(),
            BOOKED,
            created_at.isoformat(),
        )
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO appointments (patient_name, patient_phone, service_id, doctor_id, "
                "start_at, end_at, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                values,
            )
        return Appointment(
            id=cursor.lastrowid,
            patient_name=patient_name,
            patient_phone=patient_phone,
            service_id=service_id,
            doctor_id=doctor_id,
            start_at=slot.start,
            end_at=slot.end,
            status=BOOKED,
        )

    def busy_intervals(self, doctor_id: str, day: date) -> list[Interval]:
        """Return the booked intervals of one doctor on one day."""
        rows = self._fetch(
            "SELECT start_at, end_at FROM appointments "
            "WHERE doctor_id = ? AND status = ? AND start_at >= ? AND start_at < ?",
            (doctor_id, BOOKED, day.isoformat(), (day + timedelta(days=1)).isoformat()),
        )
        return [
            Interval(datetime.fromisoformat(row["start_at"]), datetime.fromisoformat(row["end_at"]))
            for row in rows
        ]

    def upcoming_appointments(
        self, after: datetime, patient_phone: str | None = None
    ) -> list[Appointment]:
        """Return booked appointments starting after `after`, for one phone number when given."""
        phone_filter = "AND patient_phone = ?" if patient_phone else ""
        parameters = (BOOKED, after.isoformat(), *([patient_phone] if patient_phone else []))
        rows = self._fetch(
            f"SELECT * FROM appointments WHERE status = ? AND start_at > ? {phone_filter} "
            "ORDER BY start_at",
            parameters,
        )
        return [_appointment_from_row(row) for row in rows]

    def get_appointment(self, appointment_id: int) -> Appointment | None:
        """Return the appointment with this id, or None."""
        rows = self._fetch("SELECT * FROM appointments WHERE id = ?", (appointment_id,))
        return _appointment_from_row(rows[0]) if rows else None

    def cancel_appointment(self, appointment_id: int) -> None:
        """Mark the appointment as cancelled, freeing its slot."""
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE appointments SET status = ? WHERE id = ?", (CANCELLED, appointment_id)
            )

    def add_handover(
        self, reason: str, patient_phone: str | None, created_at: datetime
    ) -> Handover:
        """Record that the patient needs a person from the clinic."""
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "INSERT INTO handovers (reason, patient_phone, created_at) VALUES (?, ?, ?)",
                (reason, patient_phone, created_at.isoformat()),
            )
        return Handover(cursor.lastrowid, reason, patient_phone, created_at)

    def list_handovers(self) -> list[Handover]:
        """Return every hand-over request, newest first."""
        rows = self._fetch("SELECT * FROM handovers ORDER BY created_at DESC", ())
        return [
            Handover(
                row["id"],
                row["reason"],
                row["patient_phone"],
                datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def _fetch(self, query: str, parameters: tuple) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(query, parameters).fetchall()


def _appointment_from_row(row: sqlite3.Row) -> Appointment:
    return Appointment(
        id=row["id"],
        patient_name=row["patient_name"],
        patient_phone=row["patient_phone"],
        service_id=row["service_id"],
        doctor_id=row["doctor_id"],
        start_at=datetime.fromisoformat(row["start_at"]),
        end_at=datetime.fromisoformat(row["end_at"]),
        status=row["status"],
    )
