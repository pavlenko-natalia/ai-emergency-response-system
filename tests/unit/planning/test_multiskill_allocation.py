"""A2 multi-skill eligibility tests for the CSP and greedy allocators."""
from __future__ import annotations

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
from src.domain.scenario import (
    HMMParameters,
    RoadProbabilityTables,
    Scenario,
)
from src.planning.allocation import (
    ConstraintAllocator,
    GreedyAllocator,
    greedy_allocate,
)
from src.planning.repositioning import Repositioning
from src.planning.routing import Route, UcsRouter
from src.planning.schedule import Assignment
from src.planning.travel_time import EdgeCostModel

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str) -> Node:
    return Node(id=id_, name=id_, x=0.0, y=0.0, type="normal")


def _road(src: str, dst: str) -> Road:
    return Road(src=src, dst=dst, distance=10.0, speed=1.0, road_type="main")


def _graph() -> Graph:
    nodes = [_node("A"), _node("B"), _node("C")]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("B", "C"), _road("C", "B"),
    ]
    return Graph(nodes, roads)


def _responder(rid: str, caps: set[str]) -> Responder:
    return Responder(
        responder_id=rid,
        type="Ambulance",
        start_location="A",
        capabilities=frozenset(caps),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
    )


def _incident(iid: str, required: str) -> Incident:
    return Incident(
        incident_id=iid,
        location="C",
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability=required,
        timestamp=0.0,
        time_required=10.0,
    )


def _scenario(
    responders: list[Responder], incidents: list[Incident]
) -> Scenario:
    graph = _graph()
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
            status_given_weather={
                w: _OPEN for w in ("Clear", "Rain", "Storm")
            },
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


def _model(graph: Graph) -> EdgeCostModel:
    return EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _setup(responders, incidents):
    scenario = _scenario(responders, incidents)
    cost = _model(scenario.graph)
    router = UcsRouter(scenario.graph)
    return scenario, cost, router


def test_csp_requires_full_skill_superset() -> None:
    scenario, cost, router = _setup(
        [
            _responder("R_PARTIAL", {"A"}),
            _responder("R_FULL", {"A", "B"}),
        ],
        [_incident("I1", "A;B")],
    )
    result = ConstraintAllocator(scenario, cost, router).allocate(
        scenario.incidents
    )
    assert [a.responder_id for a in result.assignments] == ["R_FULL"]


def test_csp_leaves_incident_unassigned_without_superset() -> None:
    scenario, cost, router = _setup(
        [_responder("R1", {"A"}), _responder("R2", {"B"})],
        [_incident("I1", "A;B")],
    )
    result = ConstraintAllocator(scenario, cost, router).allocate(
        scenario.incidents
    )
    assert result.assignments == []
    assert result.unassigned_incident_ids == ["I1"]


def test_csp_single_skill_still_assigns() -> None:
    scenario, cost, router = _setup(
        [_responder("R1", {"A"}), _responder("R2", {"A", "B"})],
        [_incident("I1", "A")],
    )
    result = ConstraintAllocator(scenario, cost, router).allocate(
        scenario.incidents
    )
    assert len(result.assignments) == 1
    assert result.assignments[0].responder_id == "R1"


def test_allocator_scores_committed_chain_from_external_universe() -> None:
    responders = [_responder("R1", {"A"})]
    incident = _incident("I1", "A")
    scenario, cost, router = _setup(responders, [])
    assert scenario.incidents == []

    allocator = ConstraintAllocator(scenario, cost, router)
    # A committed assignment referring to an incident that is not in the
    # scenario's (empty) incident list must not raise KeyError.
    assignment = allocator.allocate(
        [incident], incident_universe=[incident]
    ).assignments[0]
    result = allocator.allocate(
        [],
        initial_chains={"R1": [assignment]},
        incident_universe=[incident],
    )
    assert result.assignments == []
    assert result.objective_value > 0.0

    greedy = greedy_allocate(
        scenario,
        [],
        cost,
        router,
        initial_chains={"R1": [assignment]},
        incident_universe=[incident],
    )
    assert greedy.objective_value > 0.0


def test_allocator_extends_chain_after_move() -> None:
    scenario, cost, router = _setup(
        [_responder("R1", {"A"})],
        [],
    )
    prior = Incident(
        incident_id="I0", location="B", priority=Priority.HIGH,
        deadline=10_000.0, required_capability="A",
        timestamp=0.0, time_required=10.0,
    )
    pending = Incident(
        incident_id="I2", location="C", priority=Priority.HIGH,
        deadline=10_000.0, required_capability="A",
        timestamp=0.0, time_required=10.0,
    )
    assignment = Assignment(
        responder_id="R1",
        incident_id="I0",
        route=Route(["A", "B"], 10.0, 10.0),
        start_time=0.0,
        arrival_time=10.0,
        busy_until=30.0,
    )
    move = Repositioning(
        responder_id="R1",
        target_node="C",
        district=3,
        route=Route(["B", "C"], 10.0, 10.0),
        start_time=30.0,
        arrival_time=40.0,
    )
    result = ConstraintAllocator(scenario, cost, router).allocate(
        [pending],
        initial_chains={"R1": [assignment, move]},
        incident_universe=[prior, pending],
    )
    assert len(result.assignments) == 1
    new = result.assignments[0]
    assert new.route.path[0] == "C"
    assert new.start_time == 40.0
    assert result.objective_value > 0.0


def test_greedy_matches_csp_eligibility() -> None:
    responders = [
        _responder("R_PARTIAL", {"A", "C"}),
        _responder("R_FULL", {"A", "B"}),
    ]
    incident = _incident("I1", "A;B")
    scenario, cost, router = _setup(responders, [incident])

    csp = ConstraintAllocator(scenario, cost, router).allocate([incident])
    greedy = greedy_allocate(scenario, [incident], cost, router)
    adapter = GreedyAllocator(scenario, cost, router).allocate([incident])

    assert [a.responder_id for a in csp.assignments] == ["R_FULL"]
    assert [a.responder_id for a in greedy.assignments] == ["R_FULL"]
    assert [a.responder_id for a in adapter.assignments] == ["R_FULL"]
