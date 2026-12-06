"""Errors raised by the booking rules. Their messages are safe to show to the agent and the patient."""


class BookingError(Exception):
    """A booking request that cannot be carried out, with a reason the patient can understand."""


class UnknownServiceError(BookingError):
    """The requested service does not exist in the clinic catalogue."""


class UnknownDoctorError(BookingError):
    """The requested doctor does not exist or does not offer the service."""


class SlotUnavailableError(BookingError):
    """The requested time is outside opening hours, in the past or already taken."""


class InvalidPatientDetailsError(BookingError):
    """The patient's name or phone number is missing or malformed."""


class AppointmentNotFoundError(BookingError):
    """No active appointment matches the given id and phone number."""
