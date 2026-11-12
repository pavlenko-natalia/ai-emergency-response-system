"""Unit tests for src.planning.allocation.greedy_allocate (Stage 10)."""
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
from src.planning.allocation import (
    AllocationConfig,
    ConstraintAllocator,
    greedy_allocate,
)
from src.planning.routing import UcsRouter
from src.planning.travel_time import EdgeCostModel, build_edge_cost_model


# ---------------------------------------------------------------------------
# Fixtures (mirror test_allocation.py, plus a divergence-specific graph)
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


def _disconnected_graph() -> Graph:
    nodes = [_node("A"), _node("B"), _node("C"), _node("D")]
    roads = [_road("A", "B"), _road("B", "A"), _road("C", "D"), _road("D", "C")]
    return Graph(nodes, roads)


def _divergence_graph() -> Graph:
    """A→B (10), A→C (40), D→B (15), D→C (5). No B↔C.

    Crafted so:
      * R1@A only can reach C after starting at A.
      * R2@D can reach both B and C, but is *not* the only responder for either.
      * Greedy: serve HIGH priority I_1 (at B) with R1 (arrival 10 vs R2's 15).
        R1 then stuck at B; I_3 (only R1 has cap Y) unreachable → unassigned.
      * CSP: MRV picks I_3 first (domain size 1). Assigns R1, then R2 to I_1.
        Both served, both on time.
    """
    nodes = [_node("A"), _node("B"), _node("C"), _node("D")]
    roads = [
        _road("A", "B", 10.0),
        _road("A", "C", 40.0),
        _road("D", "B", 15.0),
        _road("D", "C", 5.0),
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


# ---------------------------------------------------------------------------
# Trivial cases
# ---------------------------------------------------------------------------

def test_greedy_empty_incidents() -> None:
    g = _linear_graph()
    scenario = _scenario_from(g, [_responder("R1", "A", ["Medical emergency"])], [])
    r = greedy_allocate(scenario, [], _open_low_model(g), UcsRouter(g))
    assert r.assignments == []
    assert r.unassigned_incident_ids == []
    assert r.objective_value == 0.0


def test_greedy_no_responders() -> None:
    g = _linear_graph()
    inc = _incident("I1", "B")
    scenario = _scenario_from(g, [], [inc])
    r = greedy_allocate(scenario, [inc], _open_low_model(g), UcsRouter(g))
    assert r.assignments == []
    assert r.unassigned_incident_ids == ["I1"]


def test_greedy_capability_mismatch_leaves_unassigned() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Fire suppression"])
    inc = _incident("I1", "B", cap="Medical emergency")
    scenario = _scenario_from(g, [r1], [inc])
    r = greedy_allocate(scenario, [inc], _open_low_model(g), UcsRouter(g))
    assert r.assignments == []
    assert r.unassigned_incident_ids == ["I1"]


def test_greedy_unreachable_leaves_unassigned() -> None:
    g = _disconnected_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    inc = _incident("I1", "C")
    scenario = _scenario_from(g, [r1], [inc])
    r = greedy_allocate(scenario, [inc], _open_low_model(g), UcsRouter(g))
    assert r.assignments == []
    assert r.unassigned_incident_ids == ["I1"]


# ---------------------------------------------------------------------------
# Behavioural properties
# ---------------------------------------------------------------------------

def test_greedy_single_incident_picks_fastest_responder() -> None:
    """Two capable responders, one closer → greedy picks the closer one."""
    g = _linear_graph()   # A→B→C→D, 10s per edge
    r_far = _responder("R_far", "D", ["Medical emergency"])
    r_near = _responder("R_near", "A", ["Medical emergency"])
    inc = _incident("I1", "B", deadline=100.0)
    scenario = _scenario_from(g, [r_far, r_near], [inc])
    r = greedy_allocate(scenario, [inc], _open_low_model(g), UcsRouter(g))
    assert len(r.assignments) == 1
    assert r.assignments[0].responder_id == "R_near"


def test_greedy_priority_sort_sacrifices_low_priority() -> None:
    """Higher-priority incident processed first; lower one chained late."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i_high = _incident("I_high", "B", priority=Priority.HIGH,
                       deadline=15.0, time_req=100.0)
    i_low = _incident("I_low", "B", priority=Priority.LOW,
                      deadline=15.0, time_req=100.0)
    scenario = _scenario_from(g, [r1], [i_high, i_low])
    r = greedy_allocate(scenario, [i_high, i_low], _open_low_model(g),
                        UcsRouter(g))
    assert len(r.assignments) == 2
    by_inc = {a.incident_id: a for a in r.assignments}
    # Priority-first: I_high on time, I_low late.
    assert by_inc["I_high"].arrival_time <= i_high.deadline
    assert by_inc["I_low"].arrival_time > i_low.deadline


def test_greedy_chains_respect_busy_until() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", deadline=1000.0, time_req=20.0)
    i2 = _incident("I2", "C", deadline=1000.0, time_req=20.0)
    scenario = _scenario_from(g, [r1], [i1, i2])
    r = greedy_allocate(scenario, [i1, i2], _open_low_model(g), UcsRouter(g))
    assert len(r.assignments) == 2
    by_inc = {a.incident_id: a for a in r.assignments}
    assert by_inc["I2"].start_time >= by_inc["I1"].busy_until - 1e-9


def test_greedy_deadline_is_soft_assigns_even_if_late() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    inc = _incident("I1", "D", deadline=5.0)   # A→D costs 30s
    scenario = _scenario_from(g, [r1], [inc])
    r = greedy_allocate(scenario, [inc], _open_low_model(g), UcsRouter(g))
    assert len(r.assignments) == 1
    assert r.assignments[0].arrival_time > inc.deadline
    assert r.objective_value > 0


def test_greedy_deterministic() -> None:
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    r2 = _responder("R2", "D", ["Medical emergency"])
    i1 = _incident("I1", "B")
    i2 = _incident("I2", "C")
    scenario = _scenario_from(g, [r1, r2], [i1, i2])
    r_first = greedy_allocate(scenario, [i1, i2], _open_low_model(g),
                              UcsRouter(g))
    r_second = greedy_allocate(scenario, [i1, i2], _open_low_model(g),
                               UcsRouter(g))
    assert [(a.responder_id, a.incident_id) for a in r_first.assignments] == \
           [(a.responder_id, a.incident_id) for a in r_second.assignments]
    assert r_first.objective_value == pytest.approx(r_second.objective_value)


def test_greedy_respects_now_parameter() -> None:
    """Online planning: start_time must not precede `now`."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    inc = _incident("I1", "B")
    scenario = _scenario_from(g, [r1], [inc])
    r = greedy_allocate(scenario, [inc], _open_low_model(g), UcsRouter(g),
                        now=50.0)
    assert len(r.assignments) == 1
    assert r.assignments[0].start_time >= 50.0


# ---------------------------------------------------------------------------
# Divergence from CSP — the comparison case for the report
# ---------------------------------------------------------------------------

def _divergence_scenario():
    """R1@A: caps {X, Y}.  R2@D: caps {X}.  No B↔C edge.

    I_1: HIGH, at B, cap X, deadline 100
    I_3: HIGH, at C, cap Y, deadline 100   ← only R1 has cap Y

    Greedy: I_1 → R1 (arrival 10 < R2's 15).  R1 stuck at B; no B→C path,
            so I_3 unreachable → unassigned.
    CSP:    MRV picks I_3 (domain size 1).  R1→I_3 (arrival 40, on time).
            Then I_1 → R2 (arrival 15, on time).  Both assigned.
    """
    g = _divergence_graph()
    r1 = _responder("R1", "A", ["X", "Y"])
    r2 = _responder("R2", "D", ["X"])
    i1 = _incident("I_1", "B", priority=Priority.HIGH,
                   deadline=100.0, cap="X", time_req=10.0)
    i3 = _incident("I_3", "C", priority=Priority.HIGH,
                   deadline=100.0, cap="Y", time_req=10.0)
    scenario = _scenario_from(g, [r1, r2], [i1, i3])
    return g, scenario, [i1, i3]


def test_csp_dominates_greedy_on_divergence_case() -> None:
    g, scenario, incidents = _divergence_scenario()
    cost = _open_low_model(g)
    router = UcsRouter(g)

    greedy = greedy_allocate(scenario, incidents, cost, router)
    csp = ConstraintAllocator(scenario, cost, router).allocate(incidents)

    # CSP serves both; greedy only serves I_1.
    assert len(csp.assignments) == 2
    assert sorted(csp.unassigned_incident_ids) == []
    assert len(greedy.assignments) == 1
    assert greedy.unassigned_incident_ids == ["I_3"]

    # Both on time under CSP.
    for a in csp.assignments:
        incident = next(i for i in incidents if i.incident_id == a.incident_id)
        assert a.arrival_time <= incident.deadline

    # Objective dominance.
    assert csp.objective_value > greedy.objective_value
    # Greedy loses a full HIGH priority on-time bonus (3.0 weight).
    assert csp.objective_value - greedy.objective_value > 2.5


def test_csp_dominates_greedy_on_tiny_fixture(tiny_dir: Path) -> None:
    """Both plans valid; CSP objective >= greedy objective on the tiny fixture."""
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = UcsRouter(scenario.graph)

    greedy = greedy_allocate(scenario, scenario.incidents, cost, router)
    csp = ConstraintAllocator(scenario, cost, router).allocate(scenario.incidents)

    # Both produce valid plans (assigned ∪ unassigned partition the incidents).
    all_ids = {i.incident_id for i in scenario.incidents}
    for result in (greedy, csp):
        assigned = {a.incident_id for a in result.assignments}
        unassigned = set(result.unassigned_incident_ids)
        assert assigned.isdisjoint(unassigned)
        assert assigned | unassigned == all_ids

    # CSP dominance on the objective.
    assert csp.objective_value >= greedy.objective_value - 1e-9, (
        f"CSP ({csp.objective_value:.3f}) should be >= "
        f"greedy ({greedy.objective_value:.3f})"
    )

    # Both respect no-overlap per responder.
    for result in (greedy, csp):
        by_resp: dict[str, list] = {}
        for a in result.assignments:
            by_resp.setdefault(a.responder_id, []).append(a)
        for rid, chain in by_resp.items():
            chain.sort(key=lambda a: a.start_time)
            for prev, nxt in zip(chain, chain[1:]):
                assert nxt.start_time >= prev.busy_until - 1e-9, (
                    f"overlap on {rid}: {prev.incident_id} → {nxt.incident_id}"
                )


def test_greedy_matches_csp_when_no_contention() -> None:
    """No capability or route overlap → both allocators produce the same plan."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    r2 = _responder("R2", "D", ["Fire suppression"])
    i1 = _incident("I1", "B", cap="Medical emergency")
    i2 = _incident("I2", "C", cap="Fire suppression")
    scenario = _scenario_from(g, [r1, r2], [i1, i2])
    cost = _open_low_model(g)
    router = UcsRouter(g)

    greedy = greedy_allocate(scenario, [i1, i2], cost, router)
    csp = ConstraintAllocator(scenario, cost, router).allocate([i1, i2])

    g_pairs = {(a.responder_id, a.incident_id) for a in greedy.assignments}
    c_pairs = {(a.responder_id, a.incident_id) for a in csp.assignments}
    assert g_pairs == c_pairs


# ---------------------------------------------------------------------------
# Stage 14: initial_chains + adapter (needed by SimulationEngine)
# ---------------------------------------------------------------------------

def test_greedy_honours_initial_chains() -> None:
    """Committed chains are treated as fixed; new incidents chain after them."""
    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B", ts=0.0, time_req=20.0)
    i2 = _incident("I2", "C", ts=0.0, time_req=20.0)
    scenario = _scenario_from(g, [r1], [i1, i2])
    router = UcsRouter(g)
    cost = _open_low_model(g)

    # First: plan I1 only.
    first = greedy_allocate(scenario, [i1], cost, router)
    assert len(first.assignments) == 1
    a1 = first.assignments[0]

    # Second: plan I2 with I1 committed.
    second = greedy_allocate(
        scenario, [i2], cost, router,
        initial_chains={"R1": [a1]},
    )
    assert len(second.assignments) == 1
    a2 = second.assignments[0]
    # I2 must chain after I1, not compete with it.
    assert a2.start_time >= a1.busy_until - 1e-9
    # Objective includes I1's contribution.
    assert second.objective_value > 0


def test_greedy_allocator_adapter_works() -> None:
    """GreedyAllocator exposes the same allocate() interface as the CSP one."""
    from src.planning.allocation import GreedyAllocator

    g = _linear_graph()
    r1 = _responder("R1", "A", ["Medical emergency"])
    i1 = _incident("I1", "B")
    scenario = _scenario_from(g, [r1], [i1])

    adapter = GreedyAllocator(scenario, _open_low_model(g), UcsRouter(g))
    result = adapter.allocate([i1])
    assert len(result.assignments) == 1
    assert result.assignments[0].responder_id == "R1"