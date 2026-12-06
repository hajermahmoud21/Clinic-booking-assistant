"""Pure time arithmetic: which start times fit in the opening hours, and which are free."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from clinic_assistant.clinic import TimeRange


@dataclass(frozen=True)
class Interval:
    """A period of time, start included and end excluded."""

    start: datetime
    end: datetime

    def overlaps(self, other: "Interval") -> bool:
        """Return True when the two intervals share any moment."""
        return self.start < other.end and other.start < self.end


def candidate_starts(
    day: date, periods: Iterable[TimeRange], duration: timedelta, step: timedelta
) -> list[datetime]:
    """List every start time on `day` where an appointment of `duration` fits in an opening period.

    Args:
        day: The day to plan.
        periods: Opening periods of that day.
        duration: Length of the appointment.
        step: Gap between two possible start times, e.g. 15 minutes.

    Returns:
        Start times in chronological order.
    """
    return [start for period in periods for start in _starts_in_period(day, period, duration, step)]


def is_free(candidate: Interval, busy: Iterable[Interval]) -> bool:
    """Return True when `candidate` does not overlap any busy interval."""
    return not any(candidate.overlaps(taken) for taken in busy)


def _starts_in_period(
    day: date, period: TimeRange, duration: timedelta, step: timedelta
) -> list[datetime]:
    opens = datetime.combine(day, period.start)
    closes = datetime.combine(day, period.end)
    slot_count = int((closes - opens - duration) / step) + 1
    return [opens + step * index for index in range(max(slot_count, 0))]
