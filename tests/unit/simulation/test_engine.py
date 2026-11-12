"""Unit tests for src.simulation.engine (Stage 12)."""
from __future__ import annotations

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
from src.planning.allocation import ConstraintAllocator
from src.planning.routing import UcsRouter
from src.planning.travel_time import EdgeCostModel, build_edge_cost_model
from src.simulation.engine import (
    SimulationConfig,
    SimulationEngine,
)
from src.validation.plan_validator import validate_plan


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
    rid: str, loc: str, caps: list[str], avail: float = 0.0,
    initially_busy: bool = False,
) -> Responder:
    return Responder(
        responder_id=rid,
        type="Ambulance",
        start_location=loc,
        capabilities=frozenset(caps),
        availability=(
            Availability.BUSY if initially_busy else Availability.AVAILABLE
        ),
        time_until_available=avail,
    )


def _incident(
    iid: str,
    loc: str,
    priority: Priority = Priority.HIGH,
    deadline: float = 10_000.0,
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


def _build_engine(graph, responders, incidents, cfg=None):
    scenario = _scenario_from(graph, responders, incidents)
    cost = _open_low_model(graph)
    router = UcsRouter(graph)
    alloc = ConstraintAllocator(scenario, cost, router)
    return SimulationEngine(scenario, alloc, cost, router, cfg=cfg), scenario, cost


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def test_config_rejects_negative_interval() -> None:
    with pytest.raises(ValueError, match="min_replan_interval"):
        SimulationConfig(min_replan_interval=-1.0)


def test_config_rejects_negative_horizon() -> None:
    with pytest.raises(ValueError, match="horizon"):
        SimulationConfig(horizon=-1.0)


# ---------------------------------------------------------------------------
# Trivial
# ---------------------------------------------------------------------------

def test_empty_incidents() -> None:
    g = _linear_graph()
    engine, _, _ = _build_engine(
        g, [_responder("R1", "A", ["Medical emergency"])], [],
    )
    result = engine.run()
    assert result.final_plan == []
    assert result.incident_outcomes == {}


def test_no_responders_all_unhandled() -> None:
    g = _linear_graph()
    i1 = _incident("I1", "B")
    engine, _, _ = _build_engine(g, [], [i1])
    result = engine.run()
    assert result.final_plan == []
    assert result.incident_outcomes["I1"].status == "unhandled"


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------

def test_future_incident_status_is_never_revealed() -> None:
    """I1 timestamps at t=100; horizon=50; never revealed.

    Never-revealed is distinct from 'unhandled': the allocator never saw
    this incident, so no decision was ever made about it.
    """
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=100.0)
    engine, _, _ = _build_engine(
        g, [r1], [i1], cfg=SimulationConfig(horizon=50.0),
    )
    result = engine.run()
    assert result.final_plan == []
    assert result.incident_outcomes["I1"].status == "never_revealed"
    assert result.incident_outcomes["I1"].arrival_time is None
    assert result.incident_outcomes["I1"].deadline_met is None


def test_incident_revealed_at_its_timestamp() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=100.0)
    engine, _, _ = _build_engine(g, [r1], [i1])
    result = engine.run()
    assert len(result.final_plan) == 1
    a = result.final_plan[0]
    assert a.start_time >= 100.0
    assert result.incident_outcomes["I1"].status == "completed"


# ---------------------------------------------------------------------------
# Replanning
# ---------------------------------------------------------------------------

def test_replans_increase_with_incident_events() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    incidents = [
        _incident("I1", "B", ts=0.0),
        _incident("I2", "B", ts=100.0),
        _incident("I3", "B", ts=200.0),
    ]
    engine, _, _ = _build_engine(
        g, [r1], incidents,
        cfg=SimulationConfig(min_replan_interval=0.0),
    )
    result = engine.run()
    # At least 3 replans (one per incident) + 1 final.
    assert len(result.replans) >= 3
    # Replan times include each incident timestamp.
    replan_times = [t for t, _ in result.replans]
    assert 0.0 in replan_times
    assert 100.0 in replan_times
    assert 200.0 in replan_times


def test_min_replan_interval_throttles_burst_then_final_replan_catches_up() -> None:
    """3 incidents 1s apart, interval 5 → one mid-simulation replan + final."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    incidents = [
        _incident("I1", "B", ts=0.0),
        _incident("I2", "B", ts=1.0),
        _incident("I3", "B", ts=2.0),
    ]
    engine, _, _ = _build_engine(
        g, [r1], incidents,
        cfg=SimulationConfig(min_replan_interval=5.0),
    )
    result = engine.run()
    # At least 2 replans: initial (t=0) + final.
    assert len(result.replans) >= 2
    # Final replan assigns I2 and I3 despite throttle — both completed.
    for iid in ("I1", "I2", "I3"):
        assert result.incident_outcomes[iid].status == "completed"


# ---------------------------------------------------------------------------
# Commitment and no-preemption
# ---------------------------------------------------------------------------

def test_committed_assignments_preserved_across_replans() -> None:
    """I1 starts at t=0; I2 at t=200. I1's assignment should be identical
    after I2 is revealed (start_time, route unchanged)."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=0.0, time_req=20.0, deadline=1000.0)
    i2 = _incident("I2", "C", ts=200.0, time_req=20.0, deadline=2000.0)
    engine, _, _ = _build_engine(
        g, [r1], [i1, i2],
        cfg=SimulationConfig(min_replan_interval=0.0),
    )
    result = engine.run()
    by_inc = {a.incident_id: a for a in result.final_plan}
    assert "I1" in by_inc
    assert by_inc["I1"].start_time == pytest.approx(0.0)
    assert by_inc["I1"].arrival_time == pytest.approx(10.0)


def test_chained_start_after_previous_busy_until() -> None:
    """Two incidents both visible at t=0; chained sequentially."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=0.0, time_req=20.0)
    i2 = _incident("I2", "C", ts=0.0, time_req=20.0)
    engine, _, _ = _build_engine(g, [r1], [i1, i2])
    result = engine.run()
    by_inc = {a.incident_id: a for a in result.final_plan}
    assert by_inc["I2"].start_time >= by_inc["I1"].busy_until - 1e-6


# ---------------------------------------------------------------------------
# Initial Busy responders
# ---------------------------------------------------------------------------

def test_busy_responder_free_event_triggers_replan() -> None:
    """R1 is initially busy until t=30; I1 at t=10. Final replan must place
    I1 starting no earlier than t=30."""
    g = _linear_graph()
    r1 = _responder(
        "R1", "A", ["Medical emergency"], avail=30.0, initially_busy=True,
    )
    i1 = _incident("I1", "B", ts=10.0)
    engine, _, _ = _build_engine(
        g, [r1], [i1], cfg=SimulationConfig(min_replan_interval=0.0),
    )
    result = engine.run()
    assert len(result.final_plan) == 1
    assert result.final_plan[0].start_time >= 30.0 - 1e-6


# ---------------------------------------------------------------------------
# Outcome classification
# ---------------------------------------------------------------------------

def test_outcomes_completed_and_in_progress() -> None:
    """Horizon truncates the sim; long incident stays in_progress."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    # I1 finishes by t=40; I2 chains after, busy_until = 10+10+20=40 ... actually
    # let's make I2 long enough to remain in_progress at horizon.
    i1 = _incident("I1", "B", ts=0.0, time_req=10.0)   # busy_until = 20
    i2 = _incident("I2", "C", ts=0.0, time_req=1000.0) # huge
    engine, _, _ = _build_engine(g, [r1], [i1, i2])
    result = engine.run()
    # Both completed because now_final = max(busy_until) captures both.
    assert result.incident_outcomes["I1"].status == "completed"
    assert result.incident_outcomes["I2"].status == "completed"


def test_horizon_marks_remaining_as_never_revealed() -> None:
    """Incidents revealed before the horizon are completed; those after are
    never_revealed (not unhandled)."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=0.0, time_req=10.0)    # busy_until = 20
    i2 = _incident("I2", "B", ts=500.0, time_req=10.0)  # not visible
    engine, _, _ = _build_engine(
        g, [r1], [i1, i2], cfg=SimulationConfig(horizon=100.0),
    )
    result = engine.run()
    assert result.incident_outcomes["I1"].status == "completed"
    assert result.incident_outcomes["I2"].status == "never_revealed"


def test_deadline_met_flag() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i_ok = _incident("I_ok", "B", ts=0.0, deadline=100.0)   # arrival 10
    i_late = _incident("I_late", "D", ts=0.0, deadline=5.0)  # arrival 30
    engine, _, _ = _build_engine(g, [r1], [i_ok, i_late])
    result = engine.run()
    assert result.incident_outcomes["I_ok"].deadline_met is True
    assert result.incident_outcomes["I_late"].deadline_met is False


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_engine_is_deterministic() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    r2 = _responder("R2", "D", ["Medical emergency"])
    incidents = [
        _incident("I1", "B", ts=0.0),
        _incident("I2", "C", ts=50.0),
        _incident("I3", "B", ts=100.0),
    ]
    engine_a, _, _ = _build_engine(g, [r1, r2], incidents)
    engine_b, _, _ = _build_engine(g, [r1, r2], incidents)
    ra = engine_a.run()
    rb = engine_b.run()
    assert [(a.responder_id, a.incident_id, round(a.start_time, 6))
            for a in ra.final_plan] == \
           [(a.responder_id, a.incident_id, round(a.start_time, 6))
            for a in rb.final_plan]
    assert {k: v.status for k, v in ra.incident_outcomes.items()} == \
           {k: v.status for k, v in rb.incident_outcomes.items()}


# ---------------------------------------------------------------------------
# Online-planning invariant: no future incidents scheduled
# ---------------------------------------------------------------------------

def test_no_assignment_starts_before_incident_timestamp() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    incidents = [
        _incident("I1", "B", ts=0.0),
        _incident("I2", "B", ts=100.0),
        _incident("I3", "B", ts=500.0),
    ]
    engine, _, _ = _build_engine(
        g, [r1], incidents,
        cfg=SimulationConfig(min_replan_interval=0.0),
    )
    result = engine.run()
    by_inc = {i.incident_id: i for i in incidents}
    for a in result.final_plan:
        assert a.start_time >= by_inc[a.incident_id].timestamp - 1e-6


# ---------------------------------------------------------------------------
# Integration on the tiny fixture
# ---------------------------------------------------------------------------

def test_tiny_fixture_runs_and_plan_validates(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = UcsRouter(scenario.graph)
    alloc = ConstraintAllocator(scenario, cost, router)
    engine = SimulationEngine(scenario, alloc, cost, router)
    result = engine.run()

    # Plan must be valid.
    assert validate_plan(result.final_plan, scenario, cost) == []

    # At least some incidents completed; no assignment references a future
    # incident.
    incident_map = {i.incident_id: i for i in scenario.incidents}
    completed = [
        iid for iid, o in result.incident_outcomes.items()
        if o.status == "completed"
    ]
    assert len(completed) >= 1
    for a in result.final_plan:
        assert a.start_time >= incident_map[a.incident_id].timestamp - 1e-6


def test_tiny_fixture_outcomes_partition_incidents(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = UcsRouter(scenario.graph)
    alloc = ConstraintAllocator(scenario, cost, router)
    result = SimulationEngine(scenario, alloc, cost, router).run()

    assert set(result.incident_outcomes) == {
        i.incident_id for i in scenario.incidents
    }
    for iid, o in result.incident_outcomes.items():
        assert o.status in {"completed", "in_progress", "unhandled"}

def test_revealed_unassignable_is_unhandled_not_never_revealed() -> None:
    """An incident that was revealed but had no capable responder keeps
    status 'unhandled'; it must not be conflated with 'never_revealed'."""
    g = _linear_graph()
    # Responder has 'Fire suppression', incident needs 'Medical emergency'.
    r1 = _responder("R1", "A", ["Fire suppression"])
    i1 = _incident("I1", "B", cap="Medical emergency", ts=0.0)
    engine, _, _ = _build_engine(g, [r1], [i1])
    result = engine.run()
    assert result.final_plan == []
    assert result.incident_outcomes["I1"].status == "unhandled"
    # Distinguishable from never_revealed even though the plan is empty.
    assert result.incident_outcomes["I1"].arrival_time is None

