"""Unit tests for src.planning.allocation (Stage 9)."""
from __future__ import annotations

import logging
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
from src.planning.allocation import (
    AllocationConfig,
    AllocationResult,
    ConstraintAllocator,
)
from src.planning.routing import UcsRouter
from src.planning.schedule import compute_transit
from src.planning.travel_time import EdgeCostModel, build_edge_cost_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str, x: float = 0.0, y: float = 0.0) -> Node:
    return Node(id=id_, name=id_, x=x, y=y, type="normal")


def _road(src: str, dst: str, distance: float = 10.0, speed: float = 1.0) -> Road:
    return Road(src=src, dst=dst, distance=distance, speed=speed, road_type="main")


def _linear_graph() -> Graph:
    """A ── B ── C ── D, bidirectional, 10 s per edge (identity model)."""
    nodes = [_node("A"), _node("B"), _node("C"), _node("D")]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("B", "C"), _road("C", "B"),
        _road("C", "D"), _road("D", "C"),
    ]
    return Graph(nodes, roads)


def _disconnected_graph() -> Graph:
    nodes = [_node("A"), _node("B"), _node("C"), _node("D")]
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


def _scenario_from(
    graph: Graph, responders: list[Responder], incidents: list[Incident]
) -> "Scenario":
    from src.domain.scenario import (
        HMMParameters,
        RoadProbabilityTables,
        Scenario,
    )
    uniform_traffic = {t: 1.0 / 3.0 for t in TrafficState}
    return Scenario(
        nodes=list(graph.nodes_iter()),
        roads=[],
        responders=responders,
        incidents=incidents,
        road_reports=[],
        observed_traffic={},
        road_cpt=RoadProbabilityTables(
            weather_prior={"Clear": 1.0, "Rain": 0.0, "Storm": 0.0},
            status_given_weather={
                w: _OPEN for w in ("Clear", "Rain", "Storm")
            },
            citizen={s: _OPEN for s in RoadStatus},
            police={s: _OPEN for s in RoadStatus},
            sensor={s: _OPEN for s in RoadStatus},
        ),
        hmm=HMMParameters(
            initial=dict(uniform_traffic),
            transition={s: dict(uniform_traffic) for s in TrafficState},
            emission={s: dict(uniform_traffic) for s in TrafficState},
        ),
        graph=graph,
    )


def _build_alloc(
    graph: Graph,
    responders: list[Responder],
    incidents: list[Incident],
    cfg: AllocationConfig | None = None,
) -> ConstraintAllocator:
    scenario = _scenario_from(graph, responders, incidents)
    model = _open_low_model(graph)
    return ConstraintAllocator(scenario, model, UcsRouter(graph), cfg=cfg)


# ---------------------------------------------------------------------------
# AllocationConfig
# ---------------------------------------------------------------------------

def test_config_defaults() -> None:
    cfg = AllocationConfig()
    assert cfg.late_arrival_penalty > 0
    assert cfg.response_time_weight >= 0
    assert cfg.assign_score_floor >= 0
    assert cfg.max_backtrack_nodes >= 1


def test_config_rejects_missing_priority() -> None:
    with pytest.raises(ValueError, match="priority_weights missing"):
        AllocationConfig(priority_weights={Priority.HIGH: 3.0})


def test_config_rejects_negative_max_nodes() -> None:
    with pytest.raises(ValueError, match="max_backtrack_nodes"):
        AllocationConfig(max_backtrack_nodes=0)


# ---------------------------------------------------------------------------
# Empty / trivial
# ---------------------------------------------------------------------------

def test_empty_incidents_returns_empty_result() -> None:
    g = _linear_graph()
    alloc = _build_alloc(g, [_responder("R1", "A", ["Medical emergency"])], [])
    r = alloc.allocate([])
    assert r.assignments == []
    assert r.unassigned_incident_ids == []
    assert r.objective_value == 0.0


def test_no_responders_returns_all_unassigned() -> None:
    g = _linear_graph()
    inc = _incident("I1", "B")
    alloc = _build_alloc(g, [], [inc])
    r = alloc.allocate([inc])
    assert r.assignments == []
    assert r.unassigned_incident_ids == ["I1"]


# ---------------------------------------------------------------------------
# Single-incident behaviours
# ---------------------------------------------------------------------------

def test_single_incident_assigned_on_time() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", deadline=100.0)
    alloc = _build_alloc(g, [r1], [i1])
    r = alloc.allocate([i1])
    assert len(r.assignments) == 1
    a = r.assignments[0]
    assert a.responder_id == "R1"
    assert a.incident_id == "I1"
    assert a.arrival_time == pytest.approx(10.0)
    assert a.arrival_time <= i1.deadline
    assert r.objective_value > 0


def test_capability_mismatch_leaves_unassigned() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Fire suppression"])
    i1 = _incident("I1", "B", cap="Medical emergency")
    alloc = _build_alloc(g, [r1], [i1])
    r = alloc.allocate([i1])
    assert r.assignments == []
    assert r.unassigned_incident_ids == ["I1"]
    assert r.objective_value == 0.0


def test_unreachable_incident_leaves_unassigned() -> None:
    g = _disconnected_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "C")
    alloc = _build_alloc(g, [r1], [i1])
    r = alloc.allocate([i1])
    assert r.assignments == []
    assert r.unassigned_incident_ids == ["I1"]


def test_deadline_is_soft_assigns_even_if_late() -> None:
    """Incident that cannot be reached before deadline is still assigned."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    # A→D costs 30s; deadline 5 → always late.
    i1 = _incident("I1", "D", deadline=5.0)
    alloc = _build_alloc(g, [r1], [i1])
    r = alloc.allocate([i1])
    assert len(r.assignments) == 1
    a = r.assignments[0]
    assert a.arrival_time > i1.deadline
    assert r.objective_value > 0  # small late-assignment score


# ---------------------------------------------------------------------------
# Chaining
# ---------------------------------------------------------------------------

def test_chained_assignments_respect_busy_until() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", deadline=1000.0, time_req=20.0)
    i2 = _incident("I2", "C", deadline=1000.0, time_req=20.0)
    alloc = _build_alloc(g, [r1], [i1, i2])
    r = alloc.allocate([i1, i2])
    assert len(r.assignments) == 2
    a_by_inc = {a.incident_id: a for a in r.assignments}
    a1, a2 = a_by_inc["I1"], a_by_inc["I2"]
    assert a2.start_time >= a1.busy_until - 1e-9
    assert a1.route.path[-1] == "B"
    assert a2.route.path[0] == "B"


# ---------------------------------------------------------------------------
# Objective preferences
# ---------------------------------------------------------------------------

def test_prefers_on_time_over_late() -> None:
    """Two responders, one on-time capable, one late — pick the on-time one."""
    g = _linear_graph()
    # R1 at A: A→B = 10s, deadline 100 → on time.
    # R2 at D: D→B = 20s, deadline 100 → also on time actually. Use tighter deadline.
    r1 = _responder("R1", "A", ["Medical emergency"])
    r2 = _responder("R2", "D", ["Medical emergency"])
    i1 = _incident("I1", "B", deadline=15.0)  # R1: 10s (on time); R2: 20s (late)
    alloc = _build_alloc(g, [r1, r2], [i1])
    r = alloc.allocate([i1])
    assert len(r.assignments) == 1
    assert r.assignments[0].responder_id == "R1"  # closer → on time


def test_prefers_critical_over_high_when_only_one_is_reachable() -> None:
    """When chaining is physically impossible, priority weights decide.

    Trap graph: A has two outgoing edges, to B and C. B and C are sinks.
    * Serve I_Crit at B → stuck at B → can't reach C.
    * Serve I_High at C → stuck at C → can't reach B.
    Only one can be served. Critical (4.0) beats High (3.0).
    """
    nodes = [_node("A"), _node("B"), _node("C")]
    roads = [_road("A", "B"), _road("A", "C")]   # B, C are sinks
    g = Graph(nodes, roads)

    r1 = _responder("R1", "A", ["Medical emergency"])
    ic = _incident("I_Crit", "B", priority=Priority.CRITICAL, deadline=100.0)
    ih = _incident("I_High", "C", priority=Priority.HIGH, deadline=100.0)

    alloc = _build_alloc(g, [r1], [ic, ih])
    r = alloc.allocate([ic, ih])

    assert len(r.assignments) == 1
    assert r.assignments[0].incident_id == "I_Crit"
    assert r.unassigned_incident_ids == ["I_High"]


def test_late_chained_service_beats_dropping() -> None:
    """Deliberate policy: a late-but-feasible assignment is preferred to none.

    One responder, two incidents at the same location, both tight deadlines
    (only the first can be on time). Chaining is physically feasible (same
    location) but the second will be late.

    With `assign_score_floor = 0.1`, the late High contributes ≈ 0.1 to the
    objective. Both-assigned ≈ 4.088 strictly beats Critical-only ≈ 3.999.
    This is intentional: real emergency dispatch usually sends a unit even
    if it will arrive late. `assign_score_floor = 0` would tie them at 4.0,
    producing a search-order-dependent result.

    The `objective_value > 4.0` assertion is the direct evidence that the
    floor made the difference — if someone raises the floor to 0, this test
    fails and forces a documented policy decision.
    """
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    ic = _incident("I_Crit", "B", priority=Priority.CRITICAL,
                   deadline=15.0, time_req=100.0)
    ih = _incident("I_High", "B", priority=Priority.HIGH,
                   deadline=15.0, time_req=100.0)

    alloc = _build_alloc(g, [r1], [ic, ih])
    r = alloc.allocate([ic, ih])

    assert len(r.assignments) == 2
    by_inc = {a.incident_id: a for a in r.assignments}
    assert by_inc["I_Crit"].arrival_time <= ic.deadline    # on time
    assert by_inc["I_High"].arrival_time > ih.deadline     # late
    assert r.unassigned_incident_ids == []
    # Evidence the floor contributed: > 4.0 means the late I_High scored > 0.
    assert r.objective_value > 4.0

# ---------------------------------------------------------------------------
# MRV trace
# ---------------------------------------------------------------------------

def test_mrv_picks_incident_with_fewest_options_first() -> None:
    """I_easy has 2 capable responders; I_hard has 1 → MRV picks I_hard first."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency", "First aid"])
    r2 = _responder("R2", "D", ["Medical emergency"])
    i_easy = _incident("I_easy", "B", cap="Medical emergency")
    i_hard = _incident("I_hard", "C", cap="First aid")  # only R1
    alloc = _build_alloc(g, [r1, r2], [i_easy, i_hard])
    alloc.allocate([i_easy, i_hard])
    # First MRV pick should be I_hard (1 option) not I_easy (2 options).
    assert alloc.last_trace_picks[0] == "I_hard"
    assert len(alloc.last_trace_domains[0]) == 1


# ---------------------------------------------------------------------------
# Budget guard
# ---------------------------------------------------------------------------

def test_budget_guard_returns_best_so_far(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Force max_backtrack_nodes=1; expect best-so-far + warning."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", deadline=100.0)
    cfg = AllocationConfig(max_backtrack_nodes=1)
    alloc = _build_alloc(g, [r1], [i1], cfg=cfg)
    with caplog.at_level(logging.WARNING, logger="src.planning.allocation"):
        r = alloc.allocate([i1])
    assert any("max_backtrack_nodes" in rec.message for rec in caplog.records)
    # Empty plan is valid output under severe guard.
    assert isinstance(r, AllocationResult)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_allocation_is_deterministic() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    r2 = _responder("R2", "D", ["Medical emergency"])
    i1 = _incident("I1", "B")
    i2 = _incident("I2", "C")
    alloc = _build_alloc(g, [r1, r2], [i1, i2])
    r_first = alloc.allocate([i1, i2])
    r_second = alloc.allocate([i1, i2])
    assert [a.incident_id for a in r_first.assignments] == [
        a.incident_id for a in r_second.assignments
    ]
    assert r_first.objective_value == pytest.approx(r_second.objective_value)
    assert r_first.unassigned_incident_ids == r_second.unassigned_incident_ids


# ---------------------------------------------------------------------------
# Cached vs uncached cross-check
# ---------------------------------------------------------------------------

def test_compute_cached_matches_schedule_compute_transit() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "C")
    alloc = _build_alloc(g, [r1], [i1])
    # Prime the allocator's state.
    alloc._incident_map = {"I1": i1}
    alloc._route_cache = {}
    alloc._now = 0.0

    cached = alloc._compute_cached(r1, [], i1)
    direct = compute_transit(r1, [], i1, UcsRouter(g), _open_low_model(g))
    assert (cached is None) == (direct is None)
    if cached is not None and direct is not None:
        assert cached.start_time == pytest.approx(direct.start_time)
        assert cached.arrival_time == pytest.approx(direct.arrival_time)
        assert cached.busy_until == pytest.approx(direct.busy_until)
        assert cached.route.path == direct.route.path


# ---------------------------------------------------------------------------
# Integration on the tiny fixture
# ---------------------------------------------------------------------------

def test_tiny_fixture_allocation(tiny_dir: Path) -> None:
    """End-to-end on the tiny fixture: allocate all 7 incidents at now=0."""
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    alloc = ConstraintAllocator(scenario, cost, UcsRouter(scenario.graph))
    result = alloc.allocate(scenario.incidents, now=0.0)

    # Every assignment must reference a real responder and incident.
    responder_ids = {r.responder_id for r in scenario.responders}
    incident_ids = {i.incident_id for i in scenario.incidents}
    for a in result.assignments:
        assert a.responder_id in responder_ids
        assert a.incident_id in incident_ids
        assert a.busy_until >= a.arrival_time
        assert a.arrival_time >= a.start_time
    # Assigned + unassigned partitions the incident set exactly.
    assigned = {a.incident_id for a in result.assignments}
    unassigned = set(result.unassigned_incident_ids)
    assert assigned | unassigned == incident_ids
    assert assigned & unassigned == set()
    # Objective is non-negative (empty plan scores 0).
    assert result.objective_value >= 0.0


def test_tiny_fixture_no_overlap_per_responder(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    alloc = ConstraintAllocator(scenario, cost, UcsRouter(scenario.graph))
    result = alloc.allocate(scenario.incidents, now=0.0)

    by_responder: dict[str, list] = {}
    for a in result.assignments:
        by_responder.setdefault(a.responder_id, []).append(a)
    for rid, chain in by_responder.items():
        chain.sort(key=lambda a: a.start_time)
        for prev, nxt in zip(chain, chain[1:]):
            assert nxt.start_time >= prev.busy_until - 1e-9, (
                f"overlap on {rid}: {prev.incident_id} busy until "
                f"{prev.busy_until}, next {nxt.incident_id} starts "
                f"{nxt.start_time}"
            )