"""A2 engine tests: feed-driven releases, empty polls, and shift starts."""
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
from src.planning.routing import UcsRouter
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
    nodes = [_node("A"), _node("B"), _node("C")]
    roads = [
        _road("A", "B"), _road("B", "A"),
        _road("B", "C"), _road("C", "B"),
    ]
    return Graph(nodes, roads)


def _responder(
    *intervals: ShiftInterval, location: str = "A"
) -> Responder:
    return Responder(
        responder_id="R1",
        type="Ambulance",
        start_location=location,
        capabilities=frozenset({"First aid"}),
        availability=Availability.AVAILABLE,
        time_until_available=0.0,
        shift_intervals=intervals,
    )


def _incident(iid: str, ts: float) -> Incident:
    return Incident(
        incident_id=iid,
        location="B",
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability="First aid",
        timestamp=ts,
        time_required=10.0,
    )


def _scenario(responder: Responder, incidents: list[Incident]) -> Scenario:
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


class _ScheduledFeed:
    """Fake feed releasing predefined incidents at fixed poll times."""

    def __init__(
        self, schedule: dict[float, list[Incident]], end: float = 300.0
    ) -> None:
        self.schedule = schedule
        self.end = end
        self.polls: list[float] = []

    def poll(self, now: float) -> list[Incident]:
        self.polls.append(now)
        return self.schedule.pop(now, [])

    def next_release_time(self, now: float) -> float | None:
        candidates = [t for t in self.schedule if t > now]
        if candidates:
            return min(candidates)
        return None


def _engine(
    scenario: Scenario, feed, *, horizon: float = 300.0
) -> SimulationEngine:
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
        cfg=SimulationConfig(horizon=horizon),
        feed=feed,
    )


def test_empty_polls_do_not_cause_replans() -> None:
    scenario = _scenario(_responder(), [])
    feed = _ScheduledFeed({0.0: [], 60.0: [], 120.0: [_incident("I1", 0.0)]})
    result = _engine(scenario, feed).run()
    assert 0.0 not in [t for t, _ in result.replans]
    assert 60.0 not in [t for t, _ in result.replans]
    assert 120.0 in [t for t, _ in result.replans]
    assert [a.incident_id for a in result.final_plan] == ["I1"]


def test_feed_works_with_empty_scenario_incidents() -> None:
    scenario = _scenario(_responder(), [])
    feed = _ScheduledFeed({0.0: [_incident("I1", 0.0)]})
    result = _engine(scenario, feed).run()
    assert scenario.incidents == []
    assert [a.incident_id for a in result.final_plan] == ["I1"]
    assert [i.incident_id for i in result.incident_universe] == ["I1"]
    assert result.incident_outcomes["I1"].status == "completed"


def test_shift_start_wakes_planner() -> None:
    responder = _responder(ShiftInterval(100.0, 1000.0))
    incident = _incident("I1", 0.0)
    scenario = _scenario(responder, [incident])
    result = _engine(
        scenario, StaticIncidentFeed(scenario.incidents), horizon=1000.0
    ).run()
    assert len(result.final_plan) == 1
    assert result.final_plan[0].start_time >= 100.0
    assert any(
        ev.kind == "shift_start" and ev.time == 100.0
        for ev in result.timeline
    )


def test_static_replay_keeps_exact_reveal_times() -> None:
    incidents = [_incident("I1", 0.0), _incident("I2", 50.0)]
    scenario = _scenario(_responder(), incidents)
    result = _engine(
        scenario, StaticIncidentFeed(incidents), horizon=200.0
    ).run()
    reveal_times = [
        ev.time for ev in result.timeline if ev.kind == "incident_revealed"
    ]
    assert reveal_times == [0.0, 50.0]
    assert [i.incident_id for i in result.incident_universe] == ["I1", "I2"]
