"""Unit tests for A2 shift intervals and multi-skill incident requirements."""
from __future__ import annotations

import pytest

from src.domain.entities import (
    Availability,
    Incident,
    Priority,
    Responder,
    ShiftInterval,
)


def _responder(*intervals: ShiftInterval) -> Responder:
    return Responder(
        responder_id="R1",
        type="Ambulance",
        start_location="A",
        capabilities=frozenset({"First aid", "CPR"}),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
        shift_intervals=intervals,
    )


def test_shift_interval_is_half_open() -> None:
    interval = ShiftInterval(10.0, 20.0)
    assert interval.contains(10.0)
    assert interval.contains(19.999)
    assert not interval.contains(20.0)
    assert not interval.contains(9.999)
    assert interval.duration == 10.0


@pytest.mark.parametrize(
    "start,end",
    [(-1.0, 10.0), (10.0, 10.0), (10.0, 9.0), (float("nan"), 10.0)],
)
def test_shift_interval_rejects_invalid_bounds(start: float, end: float) -> None:
    with pytest.raises(ValueError):
        ShiftInterval(start, end)


def test_responder_without_shifts_is_always_on_duty() -> None:
    responder = _responder()
    assert responder.is_on_duty(-100.0)
    assert responder.is_on_duty(0.0)
    assert responder.is_on_duty(10**9)


def test_responder_sorts_and_checks_shift_overlap() -> None:
    responder = _responder(ShiftInterval(100.0, 200.0), ShiftInterval(0.0, 50.0))
    assert [(s.start, s.end) for s in responder.shift_intervals] == [
        (0.0, 50.0),
        (100.0, 200.0),
    ]
    assert responder.is_on_duty(0.0)
    assert not responder.is_on_duty(75.0)
    assert responder.is_on_duty(100.0)
    assert not responder.is_on_duty(200.0)

    with pytest.raises(ValueError, match="overlap"):
        _responder(ShiftInterval(0.0, 100.0), ShiftInterval(50.0, 150.0))


def test_adjacent_shift_intervals_are_allowed() -> None:
    responder = _responder(ShiftInterval(0.0, 50.0), ShiftInterval(50.0, 100.0))
    assert responder.is_on_duty(49.999)
    assert responder.is_on_duty(50.0)
    assert responder.is_on_duty(99.999)
    assert not responder.is_on_duty(100.0)


def _incident(required: str) -> Incident:
    return Incident(
        incident_id="I1",
        location="A",
        priority=Priority.HIGH,
        deadline=100.0,
        required_capability=required,
        timestamp=0.0,
        time_required=10.0,
    )


def test_incident_parses_semicolon_separated_skills() -> None:
    incident = _incident("Medical emergency; First aid;CPR")
    assert incident.required_capability == "Medical emergency; First aid;CPR"
    assert incident.required_capabilities == frozenset(
        {"Medical emergency", "First aid", "CPR"}
    )


def test_single_skill_incident_is_unchanged() -> None:
    incident = _incident("Medical emergency")
    assert incident.required_capabilities == frozenset({"Medical emergency"})


@pytest.mark.parametrize("required", ["", "   ", ";", " ; "])
def test_incident_rejects_empty_skill_set(required: str) -> None:
    with pytest.raises(ValueError, match="required_capability"):
        _incident(required)
