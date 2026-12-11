"""Shift-aware scheduling tests (A2 Phase 3)."""
from __future__ import annotations

import pytest

from src.domain.entities import (
    Availability,
    Incident,
    Node,
    Priority,
    Responder,
    Road,
    RoadStatus,
    ShiftInterval,
    TrafficState,
)
from src.domain.graph import Graph
from src.planning.routing import UcsRouter
from src.planning.repositioning import Repositioning
from src.planning.schedule import (
    Assignment,
    compute_transit,
    earliest_on_duty_start,
)
from src.planning.travel_time import EdgeCostModel

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str) -> Node:
    return Node(id=id_, name=id_, x=0.0, y=0.0, type="normal")


def _road(src: str, dst: str) -> Road:
    return Road(src=src, dst=dst, distance=10.0, speed=1.0, road_type="main")


def _graph() -> Graph:
    nodes = [_node("A"), _node("B"), _node("C"), _node("D")]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("B", "C"), _road("C", "B"),
        _road("C", "D"), _road("D", "C"),
    ]
    return Graph(nodes, roads)


def _cost(graph: Graph) -> EdgeCostModel:
    return EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _responder(*intervals: ShiftInterval) -> Responder:
    return Responder(
        responder_id="R1",
        type="Ambulance",
        start_location="A",
        capabilities=frozenset({"First aid"}),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
        shift_intervals=intervals,
    )


def _incident(time_required: float = 10.0) -> Incident:
    return Incident(
        incident_id="I1",
        location="C",
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability="First aid",
        timestamp=0.0,
        time_required=time_required,
    )


def test_earliest_on_duty_start_without_shifts() -> None:
    assert earliest_on_duty_start(_responder(), 75.0, 10.0) == 75.0


def test_earliest_on_duty_start_non_strict() -> None:
    responder = _responder(ShiftInterval(0, 50), ShiftInterval(100, 200))
    assert earliest_on_duty_start(responder, 10.0, 999.0) == 10.0
    assert earliest_on_duty_start(responder, 75.0, 999.0) == 100.0
    assert earliest_on_duty_start(responder, 200.0, 10.0) is None
    assert earliest_on_duty_start(responder, 250.0, 10.0) is None


def test_earliest_on_duty_start_strict_completion() -> None:
    responder = _responder(ShiftInterval(0, 50), ShiftInterval(100, 200))
    assert earliest_on_duty_start(
        responder, 0.0, 40.0, require_completion=True
    ) == 0.0
    assert earliest_on_duty_start(
        responder, 0.0, 100.0, require_completion=True
    ) == 100.0
    assert earliest_on_duty_start(
        responder, 120.0, 100.0, require_completion=True
    ) is None


def test_compute_transit_uses_next_shift() -> None:
    graph = _graph()
    cost = _cost(graph)
    responder = _responder(ShiftInterval(100, 200))
    assignment = compute_transit(
        responder, [], _incident(), UcsRouter(graph), cost
    )
    assert assignment is not None
    assert assignment.start_time == 100.0
    assert assignment.arrival_time == pytest.approx(120.0)
    assert assignment.busy_until == pytest.approx(130.0)


def test_compute_transit_allows_overrun_by_default() -> None:
    graph = _graph()
    cost = _cost(graph)
    responder = _responder(ShiftInterval(0, 15))
    assignment = compute_transit(
        responder, [], _incident(), UcsRouter(graph), cost
    )
    assert assignment is not None
    assert assignment.start_time == 0.0
    assert assignment.busy_until == pytest.approx(30.0)
    assert responder.is_on_duty(assignment.start_time)


def test_compute_transit_strict_completion_rejects_overrun() -> None:
    graph = _graph()
    cost = _cost(graph)
    responder = _responder(ShiftInterval(0, 15))
    assert compute_transit(
        responder, [], _incident(), UcsRouter(graph), cost,
        require_shift_completion=True,
    ) is None


def test_compute_transit_strict_uses_next_fitting_shift() -> None:
    graph = _graph()
    cost = _cost(graph)
    responder = _responder(ShiftInterval(0, 15), ShiftInterval(100, 200))
    assignment = compute_transit(
        responder, [], _incident(), UcsRouter(graph), cost,
        require_shift_completion=True,
    )
    assert assignment is not None
    assert assignment.start_time == 100.0
    assert assignment.busy_until == pytest.approx(130.0)


def test_compute_transit_starts_after_move_target() -> None:
    graph = _graph()
    responder = _responder()
    assignment = Assignment(
        responder_id="R1",
        incident_id="I0",
        route=_route(["A", "B"], time=10.0),
        start_time=0.0,
        arrival_time=10.0,
        busy_until=30.0,
    )
    move = Repositioning(
        responder_id="R1",
        target_node="C",
        district=3,
        route=_route(["B", "C"], time=10.0),
        start_time=30.0,
        arrival_time=40.0,
    )
    incident = _incident()  # located at C? no: _incident location is C
    # Keep the incident at C: the assignment can start immediately at the
    # staging node once the move ends.
    result = compute_transit(
        responder, [assignment, move], incident, UcsRouter(graph), _cost(graph)
    )
    assert result is not None
    assert result.route.path[0] == "C"
    assert result.start_time == 40.0
    assert result.arrival_time == 40.0


def _route(path: list[str], time: float) -> object:
    from src.planning.routing import Route
    return Route(path=path, total_time=time, total_distance=time)


def test_assignment_end_time_property() -> None:
    graph = _graph()
    responder = _responder()
    assignment = compute_transit(
        responder, [], _incident(), UcsRouter(graph), _cost(graph)
    )
    assert assignment is not None
    assert isinstance(assignment, Assignment)
    assert assignment.end_time == assignment.busy_until
