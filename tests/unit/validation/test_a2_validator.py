"""A2 validator tests: multi-skill supersets and duty intervals."""
from __future__ import annotations

import dataclasses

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
from src.domain.scenario import (
    HMMParameters,
    RoadProbabilityTables,
    Scenario,
)
from src.planning.repositioning import Repositioning
from src.planning.routing import Route
from src.planning.schedule import Assignment
from src.planning.travel_time import EdgeCostModel
from src.validation.plan_validator import validate_plan

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str) -> Node:
    return Node(id=id_, name=id_, x=0.0, y=0.0, type="normal")


def _road(src: str, dst: str) -> Road:
    return Road(src=src, dst=dst, distance=10.0, speed=1.0, road_type="main")


def _graph() -> Graph:
    return Graph(
        [_node("A"), _node("B")],
        [_road("A", "B"), _road("B", "A")],
    )


def _responder(
    caps: set[str], *intervals: ShiftInterval
) -> Responder:
    return Responder(
        responder_id="R1",
        type="Ambulance",
        start_location="A",
        capabilities=frozenset(caps),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
        shift_intervals=intervals,
    )


def _incident(required: str, time_required: float = 10.0) -> Incident:
    return Incident(
        incident_id="I1",
        location="B",
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability=required,
        timestamp=0.0,
        time_required=time_required,
    )


def _scenario(responder: Responder, incident: Incident) -> Scenario:
    graph = _graph()
    uniform = {t: 1.0 / 3.0 for t in TrafficState}
    return Scenario(
        nodes=list(graph.nodes_iter()),
        roads=[],
        responders=[responder],
        incidents=[incident],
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


def _cost(graph: Graph) -> EdgeCostModel:
    return EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _assignment(start: float, time_required: float = 10.0) -> Assignment:
    route = Route(path=("A", "B"), total_time=10.0, total_distance=10.0)
    arrival = start + 10.0
    return Assignment(
        responder_id="R1",
        incident_id="I1",
        route=route,
        start_time=start,
        arrival_time=arrival,
        busy_until=arrival + time_required,
    )


def test_partial_skill_responder_is_flagged() -> None:
    responder = _responder({"A"})
    incident = _incident("A;B")
    scenario = _scenario(responder, incident)
    violations = validate_plan([_assignment(0.0)], scenario, _cost(scenario.graph))
    assert [v.kind for v in violations] == ["capability_mismatch"]
    assert "B" in violations[0].detail


def test_full_skill_superset_passes() -> None:
    responder = _responder({"A", "B", "C"})
    incident = _incident("A;B")
    scenario = _scenario(responder, incident)
    assert validate_plan(
        [_assignment(0.0)], scenario, _cost(scenario.graph)
    ) == []


def test_start_exactly_at_shift_end_is_off_duty() -> None:
    responder = _responder({"A"}, ShiftInterval(0.0, 50.0))
    scenario = _scenario(responder, _incident("A"))
    violations = validate_plan(
        [_assignment(50.0)], scenario, _cost(scenario.graph)
    )
    assert [v.kind for v in violations] == ["off_duty_start"]


def test_start_inside_shift_passes() -> None:
    responder = _responder({"A"}, ShiftInterval(40.0, 50.0))
    scenario = _scenario(responder, _incident("A"))
    assert validate_plan(
        [_assignment(40.0)], scenario, _cost(scenario.graph)
    ) == []


def test_shift_overrun_allowed_by_default() -> None:
    responder = _responder({"A"}, ShiftInterval(0.0, 15.0))
    scenario = _scenario(responder, _incident("A", time_required=25.0))
    assert validate_plan(
        [_assignment(0.0, time_required=25.0)],
        scenario,
        _cost(scenario.graph),
    ) == []


def test_strict_shift_completion_flags_overrun() -> None:
    responder = _responder({"A"}, ShiftInterval(0.0, 15.0))
    scenario = _scenario(responder, _incident("A", time_required=25.0))
    violations = validate_plan(
        [_assignment(0.0, time_required=25.0)],
        scenario,
        _cost(scenario.graph),
        require_shift_completion=True,
    )
    assert [v.kind for v in violations] == ["shift_completion_overrun"]


def _two_incident_scenario() -> tuple[Scenario, EdgeCostModel]:
    responder = _responder({"A"})
    graph = _graph()
    incident1 = Incident(
        incident_id="I1", location="B", priority=Priority.HIGH,
        deadline=10_000.0, required_capability="A",
        timestamp=0.0, time_required=10.0,
    )
    incident2 = Incident(
        incident_id="I2", location="A", priority=Priority.HIGH,
        deadline=10_000.0, required_capability="A",
        timestamp=0.0, time_required=10.0,
    )
    scenario = _scenario(responder, incident1)
    scenario.incidents.append(incident2)
    return scenario, _cost(graph)


def _chain_assignment(iid: str, path: list[str], start: float) -> Assignment:
    time = 10.0 * (len(path) - 1)
    route = Route(
        path=path, total_time=time, total_distance=time
    )
    arrival = start + time
    return Assignment(
        responder_id="R1",
        incident_id=iid,
        route=route,
        start_time=start,
        arrival_time=arrival,
        busy_until=arrival + 10.0,
    )


def test_assignment_move_assignment_chain_validates() -> None:
    scenario, cost = _two_incident_scenario()
    a1 = _chain_assignment("I1", ["A", "B"], 0.0)
    move = Repositioning(
        responder_id="R1",
        target_node="A",
        district=0,
        route=Route(["B", "A"], 10.0, 10.0),
        start_time=20.0,
        arrival_time=30.0,
    )
    a2 = _chain_assignment("I2", ["A"], 30.0)
    assert validate_plan(
        [a1, a2], scenario, cost, repositionings=[move]
    ) == []


def test_missing_move_breaks_assignment_chain() -> None:
    scenario, cost = _two_incident_scenario()
    a1 = _chain_assignment("I1", ["A", "B"], 0.0)
    a2 = _chain_assignment("I2", ["A"], 30.0)
    kinds = [
        v.kind for v in validate_plan(
            [a1, a2], scenario, cost, repositionings=[]
        )
    ]
    assert "chain_broken" in kinds


def _move(start: float = 10.0, total_time: float = 10.0, *, intervals=()):
    responder = _responder({"A"}, *intervals)
    incident = _incident("A")
    scenario = _scenario(responder, incident)
    move = Repositioning(
        responder_id="R1",
        target_node="B",
        district=0,
        route=Route(["A", "B"], total_time, total_time),
        start_time=start,
        arrival_time=start + total_time,
    )
    return scenario, move


def test_move_with_bad_route_cost_is_flagged() -> None:
    scenario, move = _move(total_time=99.0)
    kinds = [
        v.kind for v in validate_plan(
            [], scenario, _cost(scenario.graph), repositionings=[move]
        )
    ]
    assert "move_route_cost_mismatch" in kinds
    assert "move_route_distance_mismatch" in kinds


def test_move_outside_shift_is_flagged() -> None:
    scenario, move = _move(start=50.0, intervals=(ShiftInterval(0.0, 15.0),))
    kinds = [
        v.kind for v in validate_plan(
            [], scenario, _cost(scenario.graph), repositionings=[move]
        )
    ]
    assert "move_off_duty" in kinds


def test_move_overrunning_shift_is_flagged() -> None:
    scenario, move = _move(start=50.0, intervals=(ShiftInterval(0.0, 55.0),))
    kinds = [
        v.kind for v in validate_plan(
            [], scenario, _cost(scenario.graph), repositionings=[move]
        )
    ]
    assert "move_shift_completion_overrun" in kinds


def test_no_shift_responder_is_unrestricted() -> None:
    responder = _responder({"A"})
    scenario = _scenario(responder, _incident("A"))
    assert validate_plan(
        [_assignment(10**6)], scenario, _cost(scenario.graph)
    ) == []
