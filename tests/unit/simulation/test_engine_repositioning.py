"""A2 engine repositioning lifecycle tests."""
from __future__ import annotations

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
from src.planning.allocation import ConstraintAllocator
from src.planning.repositioning import Repositioning, RepositioningContext
from src.planning.routing import Route, UcsRouter
from src.planning.travel_time import EdgeCostModel
from src.simulation.engine import SimulationConfig, SimulationEngine
from src.simulation.feed import StaticIncidentFeed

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


def _incident(iid: str, location: str, ts: float) -> Incident:
    return Incident(
        incident_id=iid,
        location=location,
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability="First aid",
        timestamp=ts,
        time_required=10.0,
    )


def _scenario(
    responder: Responder, incidents: list[Incident]
) -> Scenario:
    graph = _graph()
    uniform = {t: 1.0 / 3.0 for t in TrafficState}
    return Scenario(
        nodes=list(graph.nodes_iter()),
        roads=[],
        responders=[responder],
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


class _StubPolicy:
    def __init__(self, move_at: float = 10.0, target: str = "C") -> None:
        self.move_at = move_at
        self.target = target
        self.calls: list[tuple[str, float]] = []
        self.moved = False

    def propose(
        self,
        context: RepositioningContext,
        responder: Responder,
        chain,
    ) -> Repositioning | None:
        self.calls.append((responder.responder_id, context.now))
        if self.moved or context.now < self.move_at:
            return None
        self.moved = True
        route = Route(["A", "B", "C"], 20.0, 20.0)
        return Repositioning(
            responder_id=responder.responder_id,
            target_node=self.target,
            district=3,
            route=route,
            start_time=context.now,
            arrival_time=context.now + route.total_time,
        )


class _InvalidPolicy(_StubPolicy):
    def propose(self, context, responder, chain):
        self.calls.append((responder.responder_id, context.now))
        return Repositioning(
            responder_id=responder.responder_id,
            target_node="C",
            district=3,
            route=Route(["B", "C"], 10.0, 10.0),
            start_time=context.now,
            arrival_time=context.now + 10.0,
        )


def _engine(scenario: Scenario, feed, policy, *, horizon=100.0, tick=10.0):
    graph = scenario.graph
    cost = EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )
    router = UcsRouter(graph)
    allocator = ConstraintAllocator(scenario, cost, router)
    return SimulationEngine(
        scenario,
        allocator,
        cost,
        router,
        cfg=SimulationConfig(
            horizon=horizon, policy_tick=tick, max_move_duration_s=600.0
        ),
        feed=feed,
        repositioner=policy,
    )


def test_policy_commits_move_and_records_arrival() -> None:
    scenario = _scenario(_responder(), [])
    policy = _StubPolicy(move_at=10.0)
    result = _engine(
        scenario, StaticIncidentFeed([]), policy
    ).run()
    assert len(result.repositionings) == 1
    move = result.repositionings[0]
    assert move.start_time == 10.0
    assert move.arrival_time == 30.0
    assert result.final_plan == []
    kinds = [ev.kind for ev in result.timeline]
    assert "reposition" in kinds
    assert "reposition_arrived" in kinds


def test_incident_during_move_starts_after_arrival() -> None:
    scenario = _scenario(
        _responder(), [_incident("I1", "D", 20.0)]
    )
    policy = _StubPolicy(move_at=10.0)
    result = _engine(
        scenario, StaticIncidentFeed(scenario.incidents), policy
    ).run()
    assert len(result.repositionings) == 1
    assert len(result.final_plan) == 1
    assignment = result.final_plan[0]
    assert assignment.route.path[0] == "C"
    assert assignment.start_time >= 30.0


def test_invalid_move_is_skipped() -> None:
    scenario = _scenario(_responder(), [])
    policy = _InvalidPolicy()
    result = _engine(
        scenario, StaticIncidentFeed([]), policy
    ).run()
    assert policy.calls
    assert result.repositionings == []


def test_off_duty_responder_is_not_asked_before_shift() -> None:
    scenario = _scenario(_responder(ShiftInterval(50.0, 200.0)), [])
    policy = _StubPolicy(move_at=0.0)
    result = _engine(
        scenario, StaticIncidentFeed([]), policy
    ).run()
    assert policy.calls
    assert all(now >= 50.0 for _, now in policy.calls)
    assert len(result.repositionings) == 1


def test_infinite_horizon_with_policy_terminates() -> None:
    scenario = _scenario(_responder(), [_incident("I1", "D", 0.0)])
    policy = _StubPolicy(move_at=0.0)
    result = _engine(
        scenario,
        StaticIncidentFeed(scenario.incidents),
        policy,
        horizon=float("inf"),
    ).run()
    assert result.final_plan
