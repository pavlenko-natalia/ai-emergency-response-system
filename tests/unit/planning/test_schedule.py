"""Unit tests for src.planning.schedule (Stage 8)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from src.domain.entities import (
    Availability,
    Incident,
    Node,
    Priority,
    Responder,
    Road,
    RoadStatus,
    TrafficState,
)
from src.domain.graph import Graph
from src.io.loader import build_scenario
from src.planning.routing import UcsRouter
from src.planning.schedule import (
    Assignment,
    compute_transit,
    responder_position,
    responder_ready_time,
)
from src.planning.travel_time import EdgeCostModel, build_edge_cost_model


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str, x: float, y: float) -> Node:
    return Node(id=id_, name=id_, x=x, y=y, type="normal")


def _road(src: str, dst: str, distance: float = 10.0, speed: float = 1.0) -> Road:
    return Road(src=src, dst=dst, distance=distance, speed=speed, road_type="main")


def _linear_graph() -> Graph:
    """A ── B ── C ── D, bidirectional, each edge cost 10 s (identity model)."""
    nodes = [
        _node("A", 0.0, 0.0),
        _node("B", 10.0, 0.0),
        _node("C", 20.0, 0.0),
        _node("D", 30.0, 0.0),
    ]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("B", "C"), _road("C", "B"),
        _road("C", "D"), _road("D", "C"),
    ]
    return Graph(nodes, roads)


def _disconnected_graph() -> Graph:
    """A ── B  ...  C ── D (two components)."""
    nodes = [
        _node("A", 0.0, 0.0),
        _node("B", 10.0, 0.0),
        _node("C", 20.0, 0.0),
        _node("D", 30.0, 0.0),
    ]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("C", "D"), _road("D", "C"),
    ]
    return Graph(nodes, roads)


def _open_low_model(graph: Graph) -> EdgeCostModel:
    return EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _blocked_model(graph: Graph, src: str, dst: str) -> EdgeCostModel:
    blocked = {s: (1.0 if s == RoadStatus.BLOCKED else 0.0) for s in RoadStatus}
    return EdgeCostModel(
        graph=graph,
        status_beliefs={(src, dst): blocked},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _responder(
    rid: str = "R1", loc: str = "A", avail: float = 0.0
) -> Responder:
    return Responder(
        responder_id=rid,
        type="Ambulance",
        start_location=loc,
        capabilities=frozenset({"Medical emergency"}),
        availability=Availability.AVAILABLE,
        time_until_available=avail,
    )


def _incident(
    iid: str = "I1",
    loc: str = "D",
    ts: float = 0.0,
    time_req: float = 20.0,
    deadline: float = 1_000.0,
) -> Incident:
    return Incident(
        incident_id=iid,
        location=loc,
        priority=Priority.HIGH,
        deadline=deadline,
        required_capability="Medical emergency",
        timestamp=ts,
        time_required=time_req,
    )


# ---------------------------------------------------------------------------
# responder_position
# ---------------------------------------------------------------------------

def test_responder_position_empty_chain_is_start_location() -> None:
    r = _responder(loc="A")
    assert responder_position(r, []) == "A"


def test_responder_position_returns_last_route_node() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    a = compute_transit(r, [], _incident(loc="C"), UcsRouter(g), model)
    assert a is not None
    assert a.route.path[-1] == "C"
    assert responder_position(r, [a]) == "C"


# ---------------------------------------------------------------------------
# responder_ready_time
# ---------------------------------------------------------------------------

def test_responder_ready_time_empty_chain_from_availability() -> None:
    r = _responder(avail=10.0)
    assert responder_ready_time(r, []) == 10.0


def test_responder_ready_time_empty_chain_available_now() -> None:
    r = _responder(avail=0.0)
    assert responder_ready_time(r, []) == 0.0


def test_responder_ready_time_with_chain_uses_busy_until() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    inc = _incident(loc="B", time_req=20.0)
    a = compute_transit(r, [], inc, UcsRouter(g), model)
    assert a is not None
    # arrival = 0 + 10 (A→B) = 10; busy_until = 10 + 20 = 30
    assert a.busy_until == pytest.approx(30.0)
    assert responder_ready_time(r, [a]) == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# compute_transit — first assignment
# ---------------------------------------------------------------------------

def test_first_assignment_start_time_equals_availability() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(avail=10.0)
    inc = _incident(loc="B", time_req=20.0)
    a = compute_transit(r, [], inc, UcsRouter(g), model)
    assert a is not None
    assert a.start_time == pytest.approx(10.0)
    assert a.arrival_time == pytest.approx(20.0)   # 10 + A→B cost
    assert a.busy_until == pytest.approx(40.0)     # 20 + 20


def test_first_assignment_route_starts_at_start_location() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    inc = _incident(loc="C")
    a = compute_transit(r, [], inc, UcsRouter(g), model)
    assert a is not None
    assert a.route.path[0] == "A"
    assert a.route.path[-1] == "C"
    assert a.route.total_time == pytest.approx(20.0)  # A→B→C


# ---------------------------------------------------------------------------
# compute_transit — start_time = max(ready, incident.timestamp, now)
# ---------------------------------------------------------------------------

def test_start_time_waits_for_incident_timestamp() -> None:
    """Responder available at t=0, incident appears at t=100 → start at t=100."""
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(avail=0.0)
    inc = _incident(loc="B", ts=100.0)
    a = compute_transit(r, [], inc, UcsRouter(g), model)
    assert a is not None
    assert a.start_time == pytest.approx(100.0)
    assert a.arrival_time == pytest.approx(110.0)  # 100 + 10


def test_start_time_respects_now() -> None:
    """Online: incident timestamped 100 but replanned at now=500 starts at 500."""
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(avail=0.0)
    inc = _incident(loc="B", ts=100.0)
    a = compute_transit(r, [], inc, UcsRouter(g), model, now=500.0)
    assert a is not None
    assert a.start_time == pytest.approx(500.0)
    assert a.arrival_time == pytest.approx(510.0)


def test_start_time_default_now_is_zero() -> None:
    """Stage 9 offline planning: caller omits now; default 0.0 applies."""
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(avail=0.0)
    inc = _incident(loc="B", ts=5.0)
    a = compute_transit(r, [], inc, UcsRouter(g), model)
    assert a is not None
    assert a.start_time == pytest.approx(5.0)   # max(0, 5, 0) = 5


def test_start_time_uses_ready_when_it_dominates() -> None:
    """When responder is still busy past both timestamp and now, ready wins."""
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(avail=100.0)
    inc = _incident(loc="B", ts=0.0)
    a = compute_transit(r, [], inc, UcsRouter(g), model, now=50.0)
    assert a is not None
    assert a.start_time == pytest.approx(100.0)  # max(100, 0, 50)


# ---------------------------------------------------------------------------
# compute_transit — chaining
# ---------------------------------------------------------------------------

def test_chained_start_time_after_previous_busy_until() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    router = UcsRouter(g)
    a1 = compute_transit(r, [], _incident(iid="I1", loc="B", time_req=20.0),
                         router, model)
    assert a1 is not None
    # a1: start=0, arrival=10, busy_until=30
    a2 = compute_transit(r, [a1], _incident(iid="I2", loc="C", time_req=20.0),
                         router, model)
    assert a2 is not None
    assert a2.start_time == pytest.approx(30.0)
    assert a2.arrival_time == pytest.approx(40.0)   # 30 + B→C=10
    assert a2.busy_until == pytest.approx(60.0)


def test_chained_route_starts_at_previous_incident_location() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    router = UcsRouter(g)
    a1 = compute_transit(r, [], _incident(iid="I1", loc="B", time_req=20.0),
                         router, model)
    assert a1 is not None
    a2 = compute_transit(r, [a1], _incident(iid="I2", loc="D", time_req=20.0),
                         router, model)
    assert a2 is not None
    assert a2.route.path[0] == "B"
    assert a2.route.path[-1] == "D"


def test_chained_three_incidents() -> None:
    """A→B→C→D, three chained assignments, times accumulate correctly."""
    g = _linear_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    router = UcsRouter(g)

    a1 = compute_transit(r, [], _incident(iid="I1", loc="B", time_req=20.0),
                         router, model)
    assert a1 is not None
    a2 = compute_transit(r, [a1], _incident(iid="I2", loc="C", time_req=20.0),
                         router, model)
    assert a2 is not None
    a3 = compute_transit(r, [a1, a2], _incident(iid="I3", loc="D", time_req=20.0),
                         router, model)
    assert a3 is not None
    assert a3.start_time == pytest.approx(60.0)   # a2.busy_until
    assert a3.arrival_time == pytest.approx(70.0)
    assert a3.busy_until == pytest.approx(90.0)


# ---------------------------------------------------------------------------
# compute_transit — infeasibility
# ---------------------------------------------------------------------------

def test_transit_no_route_returns_none() -> None:
    g = _disconnected_graph()
    model = _open_low_model(g)
    r = _responder(loc="A")
    inc = _incident(loc="C")
    assert compute_transit(r, [], inc, UcsRouter(g), model) is None


def test_transit_returns_none_when_path_blocked() -> None:
    """A→D requires B→C; block it, and no path remains."""
    g = _linear_graph()
    model = _blocked_model(g, "B", "C")
    r = _responder(loc="A")
    inc = _incident(loc="D")
    assert compute_transit(r, [], inc, UcsRouter(g), model) is None


def test_transit_uses_detour_when_direct_edge_blocked() -> None:
    """A→C direct edge blocked; responder detours A→B→C."""
    nodes = [
        _node("A", 0.0, 0.0),
        _node("B", 10.0, 10.0),
        _node("C", 20.0, 0.0),
    ]
    roads = [
        _road("A", "C", distance=20.0, speed=1.0),   # direct
        _road("A", "B", distance=14.14, speed=1.0),
        _road("B", "C", distance=14.14, speed=1.0),
    ]
    g = Graph(nodes, roads)
    model = _blocked_model(g, "A", "C")
    r = _responder(loc="A")
    a = compute_transit(r, [], _incident(loc="C"), UcsRouter(g), model)
    assert a is not None
    assert a.route.path == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Assignment invariants
# ---------------------------------------------------------------------------

def test_assignment_is_frozen() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    a = compute_transit(_responder(loc="A"), [], _incident(loc="B"),
                        UcsRouter(g), model)
    assert a is not None
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.start_time = 999.0  # type: ignore[misc]


def test_assignment_busy_until_equals_arrival_plus_time_required() -> None:
    g = _linear_graph()
    model = _open_low_model(g)
    a = compute_transit(
        _responder(loc="A"), [], _incident(loc="B", time_req=42.0),
        UcsRouter(g), model,
    )
    assert a is not None
    assert a.busy_until - a.arrival_time == pytest.approx(42.0)


# ---------------------------------------------------------------------------
# Integration on the tiny fixture
# ---------------------------------------------------------------------------

def test_compute_transit_on_tiny_fixture(tiny_dir: Path) -> None:
    """End-to-end: R2 (Ambulance at H1) → I4 (at N2)."""
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    responder = next(r for r in scenario.responders if r.responder_id == "R2")
    incident = next(i for i in scenario.incidents if i.incident_id == "I4")

    a = compute_transit(responder, [], incident, UcsRouter(scenario.graph), cost)
    assert a is not None
    assert a.responder_id == "R2"
    assert a.incident_id == "I4"
    assert a.route.path[0] == "H1"
    assert a.route.path[-1] == "N2"
    # Sanity: arrival is start_time + route time; busy_until adds time_required.
    assert a.arrival_time == pytest.approx(a.start_time + a.route.total_time)
    assert a.busy_until == pytest.approx(a.arrival_time + incident.time_required)