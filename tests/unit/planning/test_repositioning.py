"""A2 repositioning activity and activity-chain tests."""
from __future__ import annotations

import pytest

from src.domain.entities import (
    Availability,
    Incident,
    Priority,
    Responder,
    ShiftInterval,
)
from src.planning.repositioning import Repositioning
from src.planning.routing import Route
from src.planning.schedule import Activity, Assignment


def _route(path: list[str], time: float = 20.0) -> Route:
    return Route(path=path, total_time=time, total_distance=time * 10.0)


def test_repositioning_is_an_activity() -> None:
    move = Repositioning(
        responder_id="R1",
        target_node="C",
        district=3,
        route=_route(["B", "C"]),
        start_time=100.0,
        arrival_time=120.0,
        reason="forecast",
        predicted_value=1.5,
    )
    assert isinstance(move, Activity)
    assert move.end_time == 120.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"route": _route([]), "target_node": "C", "arrival_time": 120.0},
        {"route": _route(["B", "C"]), "target_node": "D", "arrival_time": 120.0},
        {"route": _route(["B", "C"]), "target_node": "C", "arrival_time": 99.0},
        {
            "route": _route(["B", "C"]),
            "target_node": "C",
            "arrival_time": 120.0,
            "start_time": -1.0,
        },
        {
            "route": _route(["B", "C"]),
            "target_node": "C",
            "arrival_time": 120.0,
            "district": 6,
        },
    ],
)
def test_repositioning_rejects_invalid_fields(kwargs) -> None:
    base = {
        "responder_id": "R1",
        "target_node": "C",
        "district": 3,
        "route": _route(["B", "C"]),
        "start_time": 100.0,
        "arrival_time": 120.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        Repositioning(**base)


def test_assignment_and_move_are_structurally_compatible() -> None:
    assignment = Assignment(
        responder_id="R1",
        incident_id="I1",
        route=_route(["A", "B"]),
        start_time=0.0,
        arrival_time=20.0,
        busy_until=30.0,
    )
    move = Repositioning(
        responder_id="R1",
        target_node="C",
        district=3,
        route=_route(["B", "C"]),
        start_time=30.0,
        arrival_time=50.0,
    )
    assert isinstance(assignment, Activity)
    assert assignment.end_time == 30.0
    assert move.end_time == 50.0
