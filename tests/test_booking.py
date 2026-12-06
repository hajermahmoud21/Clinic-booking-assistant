"""Tests for the booking rules."""

from datetime import date, datetime, time

import pytest

from clinic_assistant.booking import normalise_phone
from clinic_assistant.errors import (
    AppointmentNotFoundError,
    InvalidPatientDetailsError,
    SlotUnavailableError,
    UnknownDoctorError,
    UnknownServiceError,
)
from conftest import NOW, PHONE, TUESDAY


def tuesday_at(hour: int, minute: int = 0) -> datetime:
    return datetime.combine(TUESDAY, time(hour, minute))


def book_checkup(booking, start: datetime, phone: str = PHONE):
    return booking.book("Ana Pérez", phone, "checkup", start)


def test_first_free_slot_is_at_opening_time(booking):
    slots = booking.available_slots("checkup", TUESDAY)

    assert slots[0].start == tuesday_at(9, 0)


def test_past_times_are_never_offered(booking):
    slots = booking.available_slots("checkup", NOW.date())

    assert all(slot.start > NOW for slot in slots)


def test_clinic_closed_on_sunday_has_no_slots(booking):
    assert booking.available_slots("checkup", date(2027, 1, 17)) == []


def test_slot_stays_free_while_another_doctor_is_available(booking):
    book_checkup(booking, tuesday_at(9, 0))

    assert booking.available_slots("checkup", TUESDAY)[0].start == tuesday_at(9, 0)


def test_slot_disappears_when_every_doctor_is_booked(booking):
    book_checkup(booking, tuesday_at(9, 0))
    book_checkup(booking, tuesday_at(9, 0), phone="611222333")

    with pytest.raises(SlotUnavailableError):
        book_checkup(booking, tuesday_at(9, 0), phone="622333444")
    assert booking.available_slots("checkup", TUESDAY)[0].start == tuesday_at(9, 30)


@pytest.mark.parametrize(
    "start",
    [
        tuesday_at(9, 7),  # not on the 15-minute grid
        tuesday_at(13, 45),  # would run past the 14:00 lunch closing
        datetime(2027, 1, 11, 9, 0),  # already in the past
        datetime(2027, 1, 17, 10, 0),  # Sunday, closed
    ],
)
def test_booking_outside_bookable_times_is_refused(booking, start):
    with pytest.raises(SlotUnavailableError):
        book_checkup(booking, start)


def test_booking_assigns_a_doctor_who_offers_the_service(booking):
    appointment = booking.book("Ana Pérez", PHONE, "filling", tuesday_at(10, 0))

    assert appointment.doctor_id == "martin"


def test_doctor_who_does_not_offer_the_service_is_refused(booking):
    with pytest.raises(UnknownDoctorError):
        booking.available_slots("filling", TUESDAY, doctor_id="lopez")


def test_unknown_service_is_refused(booking):
    with pytest.raises(UnknownServiceError):
        booking.available_slots("massage", TUESDAY)


@pytest.mark.parametrize(("name", "phone"), [("", PHONE), ("Ana Pérez", "12345"), ("Ana", "abc")])
def test_invalid_patient_details_are_refused(booking, name, phone):
    with pytest.raises(InvalidPatientDetailsError):
        booking.book(name, phone, "checkup", tuesday_at(9, 0))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+34 600 11 22 33", "+34600112233"),
        ("600-11-22-33", "600112233"),
        ("(600) 112.233", "600112233"),
    ],
)
def test_phone_numbers_are_normalised(raw, expected):
    assert normalise_phone(raw) == expected


def test_patient_finds_appointments_with_any_phone_format(booking):
    book_checkup(booking, tuesday_at(9, 0), phone="+34600112233")

    assert len(booking.upcoming_appointments("+34 600 11 22 33")) == 1


def test_cancelling_frees_the_slot(booking):
    first = book_checkup(booking, tuesday_at(9, 0))
    book_checkup(booking, tuesday_at(9, 0), phone="611222333")

    booking.cancel(first.id, PHONE)

    assert booking.available_slots("checkup", TUESDAY)[0].start == tuesday_at(9, 0)
    assert booking.upcoming_appointments(PHONE) == []


def test_appointment_cannot_be_cancelled_with_another_phone(booking):
    appointment = book_checkup(booking, tuesday_at(9, 0))

    with pytest.raises(AppointmentNotFoundError):
        booking.cancel(appointment.id, "699999999")


def test_hand_over_is_recorded_for_staff(booking):
    booking.hand_over_to_staff("Asks about the price of implants", PHONE)

    assert booking.list_handovers()[0].patient_phone == "+34600112233"
