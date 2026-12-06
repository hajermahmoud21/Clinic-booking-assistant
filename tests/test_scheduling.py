"""Tests for start-time generation and interval overlap."""

from datetime import date, datetime, time, timedelta

import pytest

from clinic_assistant.clinic import TimeRange
from clinic_assistant.scheduling import Interval, candidate_starts, is_free

DAY = date(2027, 1, 12)
MORNING = TimeRange(time(9, 0), time(10, 0))
QUARTER = timedelta(minutes=15)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime.combine(DAY, time(hour, minute))


def test_start_times_leave_room_for_the_whole_appointment():
    starts = candidate_starts(DAY, [MORNING], timedelta(minutes=30), QUARTER)

    assert starts == [at(9, 0), at(9, 15), at(9, 30)]


def test_appointment_longer_than_the_period_has_no_start_time():
    assert candidate_starts(DAY, [MORNING], timedelta(minutes=90), QUARTER) == []


def test_start_times_cover_every_opening_period():
    afternoon = TimeRange(time(16, 0), time(16, 30))

    starts = candidate_starts(
        DAY, [MORNING, afternoon], timedelta(minutes=30), timedelta(minutes=30)
    )

    assert starts == [at(9, 0), at(9, 30), at(16, 0)]


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (Interval(at(9, 15), at(9, 45)), True),
        (Interval(at(8, 30), at(9, 0)), False),
        (Interval(at(9, 30), at(10, 0)), False),
        (Interval(at(8, 0), at(11, 0)), True),
    ],
)
def test_intervals_overlap_only_when_they_share_time(other, expected):
    assert Interval(at(9, 0), at(9, 30)).overlaps(other) is expected


def test_slot_is_free_when_nothing_overlaps():
    busy = [Interval(at(9, 0), at(9, 30))]

    assert is_free(Interval(at(9, 30), at(10, 0)), busy)
    assert not is_free(Interval(at(9, 15), at(9, 45)), busy)
