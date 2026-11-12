"""Unit tests for src.validation.plan_validator (Stage 11)."""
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
from src.planning.allocation import ConstraintAllocator, greedy_allocate
from src.planning.routing import AStarRouter, Route, UcsRouter
from src.planning.schedule import Assignment, compute_transit
from src.planning.travel_time import EdgeCostModel, build_edge_cost_model
from src.validation.plan_validator import (
    Violation,
    deadline_violations,
    validate_plan,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str) -> Node:
    return Node(id=id_, name=id_, x=0.0, y=0.0, type="normal")


def _road(src: str, dst: str, distance: float = 10.0) -> Road:
    return Road(src=src, dst=dst, distance=distance, speed=1.0, road_type="main")


def _linear_graph() -> Graph:
    nodes = [_node("A"), _node("B"), _node("C"), _node("D")]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("B", "C"), _road("C", "B"),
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


def _responder(
    rid: str, loc: str, caps: list[str], avail: float = 0.0
) -> Responder:
    return Responder(
        responder_id=rid,
        type="Ambulance",
        start_location=loc,
        capabilities=frozenset(caps),
        availability=Availability.AVAILABLE,
        time_until_available=avail,
    )


def _incident(
    iid: str,
    loc: str,
    priority: Priority = Priority.HIGH,
    deadline: float = 1000.0,
    cap: str = "Medical emergency",
    ts: float = 0.0,
    time_req: float = 10.0,
) -> Incident:
    return Incident(
        incident_id=iid,
        location=loc,
        priority=priority,
        deadline=deadline,
        required_capability=cap,
        timestamp=ts,
        time_required=time_req,
    )


def _scenario_from(graph: Graph, responders, incidents):
    from src.domain.scenario import HMMParameters, RoadProbabilityTables, Scenario

    uniform = {t: 1.0 / 3.0 for t in TrafficState}
    return Scenario(
        nodes=list(graph.nodes_iter()),
        roads=[],
        responders=responders,
        incidents=incidents,
        road_reports=[],
        observed_traffic={},
        road_cpt=RoadProbabilityTables(
            weather_prior={"Clear": 1.0, "Rain": 0.0, "Storm": 0.0},
            status_given_weather={w: _OPEN for w in ("Clear", "Rain", "Storm")},
            citizen={s: _OPEN for s in RoadStatus},
            police={s: _OPEN for s in RoadStatus},
            sensor={s: _OPEN for s in RoadStatus},
        ),
        hmm=HMMParameters(
            initial=dict(uniform),
            transition={s: dict(uniform) for s in TrafficState},
            emission={s: dict(uniform) for s in TrafficState},
        ),
        graph=graph,
    )


def _valid_single_assignment() -> tuple:
    """R1@A, I1@B, 10s edge cost, time_req=20."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", deadline=100.0, time_req=20.0)
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    a = compute_transit(r1, [], i1, UcsRouter(g), cost)
    assert a is not None
    return scenario, cost, a


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_valid_single_assignment_no_violations() -> None:
    scenario, cost, a = _valid_single_assignment()
    assert validate_plan([a], scenario, cost) == []


def test_empty_plan_no_violations() -> None:
    scenario, cost, _ = _valid_single_assignment()
    assert validate_plan([], scenario, cost) == []


# ---------------------------------------------------------------------------
# Reference-integrity failures
# ---------------------------------------------------------------------------

def test_unknown_incident() -> None:
    scenario, cost, a = _valid_single_assignment()
    bad = dataclasses.replace(a, incident_id="NOPE")
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "unknown_incident" for x in v)


def test_unknown_responder() -> None:
    scenario, cost, a = _valid_single_assignment()
    bad = dataclasses.replace(a, responder_id="NOPE")
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "unknown_responder" for x in v)


def test_duplicate_incident() -> None:
    scenario, cost, a = _valid_single_assignment()
    v = validate_plan([a, a], scenario, cost)
    assert any(x.kind == "duplicate_incident" for x in v)


# ---------------------------------------------------------------------------
# Capability / availability / future
# ---------------------------------------------------------------------------

def test_capability_mismatch() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Fire suppression"])
    i1 = _incident("I1", "B", cap="Medical emergency")
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    a = compute_transit(r1, [], i1, UcsRouter(g), cost)
    assert a is not None
    v = validate_plan([a], scenario, cost)
    assert any(x.kind == "capability_mismatch" for x in v)


def test_responder_not_available() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"], avail=100.0)
    i1 = _incident("I1", "B")
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    a = compute_transit(r1, [], i1, UcsRouter(g), cost)
    assert a is not None
    assert a.start_time == 100.0
    assert validate_plan([a], scenario, cost) == []
    # Force early start.
    bad = dataclasses.replace(
        a,
        start_time=50.0,
        arrival_time=50.0 + a.route.total_time,
        busy_until=50.0 + a.route.total_time + i1.time_required,
    )
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "responder_not_available" for x in v)


def test_future_incident() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=100.0)
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    a = compute_transit(r1, [], i1, UcsRouter(g), cost)
    assert a is not None
    assert a.start_time == 100.0
    assert validate_plan([a], scenario, cost) == []
    # Force start before incident exists.
    bad = dataclasses.replace(
        a,
        start_time=0.0,
        arrival_time=a.route.total_time,
        busy_until=a.route.total_time + i1.time_required,
    )
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "future_incident" for x in v)


# ---------------------------------------------------------------------------
# Chaining / overlap
# ---------------------------------------------------------------------------

def test_overlap() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", time_req=100.0)
    i2 = _incident("I2", "C", time_req=100.0)
    scenario = _scenario_from(g, [r1], [i1, i2])
    cost = _open_low_model(g)
    router = UcsRouter(g)
    a1 = compute_transit(r1, [], i1, router, cost)
    a2 = compute_transit(r1, [a1], i2, router, cost)
    assert a1 is not None and a2 is not None
    assert validate_plan([a1, a2], scenario, cost) == []
    # Force a2 to start during a1's busy interval.
    a2_early = dataclasses.replace(
        a2,
        start_time=a1.arrival_time,
        arrival_time=a1.arrival_time + a2.route.total_time,
        busy_until=a1.arrival_time + a2.route.total_time + i2.time_required,
    )
    v = validate_plan([a1, a2_early], scenario, cost)
    assert any(x.kind == "overlap" for x in v)


def test_chain_broken() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B")
    i2 = _incident("I2", "C")
    scenario = _scenario_from(g, [r1], [i1, i2])
    cost = _open_low_model(g)
    router = UcsRouter(g)
    a1 = compute_transit(r1, [], i1, router, cost)
    a2 = compute_transit(r1, [a1], i2, router, cost)
    assert a1 is not None and a2 is not None
    assert validate_plan([a1, a2], scenario, cost) == []
    # Force a2's route to start at A (wrong origin: a1 ends at B).
    wrong_route = Route(path=["A", "B", "C"], total_time=20.0, total_distance=20.0)
    a2_wrong = Assignment(
        responder_id="R1", incident_id="I2", route=wrong_route,
        start_time=a2.start_time,
        arrival_time=a2.start_time + wrong_route.total_time,
        busy_until=a2.start_time + wrong_route.total_time + i2.time_required,
    )
    v = validate_plan([a1, a2_wrong], scenario, cost)
    assert any(x.kind == "chain_broken" for x in v)


def test_wrong_origin() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B")
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    # Route D → C → B, ends at B (right) but starts at D (wrong).
    wrong_route = Route(path=["D", "C", "B"], total_time=20.0, total_distance=20.0)
    bad = Assignment(
        responder_id="R1", incident_id="I1", route=wrong_route,
        start_time=0.0, arrival_time=20.0, busy_until=30.0,
    )
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "wrong_origin" for x in v)


# ---------------------------------------------------------------------------
# Route-structure failures
# ---------------------------------------------------------------------------

def test_route_cost_mismatch() -> None:
    scenario, cost, a = _valid_single_assignment()
    inflated = Route(
        path=a.route.path,
        total_time=a.route.total_time + 100.0,
        total_distance=a.route.total_distance,
    )
    bad = dataclasses.replace(
        a,
        route=inflated,
        arrival_time=a.start_time + inflated.total_time,
        busy_until=a.start_time + inflated.total_time + 20.0,
    )
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "route_cost_mismatch" for x in v)


def test_route_impassable() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "D")
    scenario = _scenario_from(g, [r1], [i1])
    router = UcsRouter(g)
    open_cost = _open_low_model(g)
    a = compute_transit(r1, [], i1, router, open_cost)
    assert a is not None
    assert validate_plan([a], scenario, open_cost) == []
    # Block B→C; the same plan is now invalid.
    blocked = {s: (1.0 if s == RoadStatus.BLOCKED else 0.0) for s in RoadStatus}
    blocked_cost = EdgeCostModel(
        graph=g,
        status_beliefs={("B", "C"): blocked},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )
    v = validate_plan([a], scenario, blocked_cost)
    assert any(x.kind == "route_impassable" for x in v)


def test_route_wrong_destination() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "C")  # at C, not D
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    router = UcsRouter(g)
    a = compute_transit(r1, [], i1, router, cost)
    assert a is not None
    assert validate_plan([a], scenario, cost) == []
    # Replace with a route ending at D.
    wrong_route = router.route("A", "D", cost)
    assert wrong_route is not None
    bad = Assignment(
        responder_id="R1", incident_id="I1", route=wrong_route,
        start_time=a.start_time,
        arrival_time=a.start_time + wrong_route.total_time,
        busy_until=a.start_time + wrong_route.total_time + i1.time_required,
    )
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "route_wrong_destination" for x in v)


def test_route_disconnected() -> None:
    scenario, cost, a = _valid_single_assignment()
    # Path through a node that has no edge.
    fake_route = Route(
        path=["A", "B", "NOPE"],
        total_time=a.route.total_time,
        total_distance=a.route.total_distance,
    )
    bad = dataclasses.replace(a, route=fake_route)
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "route_disconnected" for x in v)


# ---------------------------------------------------------------------------
# Deadline (soft)
# ---------------------------------------------------------------------------

def test_deadline_violations_reports_late_arrivals() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "D", deadline=5.0)  # A→D = 30s
    scenario = _scenario_from(g, [r1], [i1])
    cost = _open_low_model(g)
    a = compute_transit(r1, [], i1, UcsRouter(g), cost)
    assert a is not None
    # Hard constraints all satisfied.
    assert validate_plan([a], scenario, cost) == []
    # But deadline check flags it.
    misses = deadline_violations([a], scenario)
    assert len(misses) == 1
    assert misses[0].kind == "deadline_missed"
    assert misses[0].assignment_idx == 0


def test_deadline_violations_empty_for_on_time() -> None:
    scenario, cost, a = _valid_single_assignment()
    assert deadline_violations([a], scenario) == []


def test_deadline_violations_skips_unknown_incident() -> None:
    scenario, cost, a = _valid_single_assignment()
    bad = dataclasses.replace(a, incident_id="NOPE")
    # Must not raise.
    assert deadline_violations([bad], scenario) == []


# ---------------------------------------------------------------------------
# Integration on the tiny fixture
# ---------------------------------------------------------------------------

def test_csp_plan_on_tiny_is_valid(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = UcsRouter(scenario.graph)
    result = ConstraintAllocator(scenario, cost, router).allocate(scenario.incidents)
    assert validate_plan(result.assignments, scenario, cost) == []


def test_greedy_plan_on_tiny_is_valid(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = UcsRouter(scenario.graph)
    result = greedy_allocate(scenario, scenario.incidents, cost, router)
    assert validate_plan(result.assignments, scenario, cost) == []


def test_astar_plan_validates_cleanly(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = AStarRouter(scenario.graph)
    result = ConstraintAllocator(scenario, cost, router).allocate(scenario.incidents)
    assert validate_plan(result.assignments, scenario, cost) == []


def test_tampered_tiny_plan_detected(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    result = ConstraintAllocator(
        scenario, cost, UcsRouter(scenario.graph)
    ).allocate(scenario.incidents)
    assert result.assignments
    bad = dataclasses.replace(result.assignments[0], incident_id="NOPE")
    v = validate_plan([bad], scenario, cost)
    assert any(x.kind == "unknown_incident" for x in v)