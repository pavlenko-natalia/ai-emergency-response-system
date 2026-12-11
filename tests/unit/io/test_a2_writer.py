"""A2 writer tests: move audit, move stats, and timeline formatting."""
from __future__ import annotations

import json
from pathlib import Path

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
from src.io.writer import (
    compute_statistics,
    write_repositionings,
    write_timeline,
)
from src.planning.repositioning import Repositioning
from src.planning.routing import Route
from src.simulation.engine import SimulationResult, TimelineEvent

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _scenario() -> Scenario:
    nodes = [
        Node(id="A", name="A", x=0.0, y=0.0, type="normal"),
        Node(id="B", name="B", x=0.0, y=0.0, type="normal"),
    ]
    roads = [
        Road(src="A", dst="B", distance=10.0, speed=1.0, road_type="main"),
        Road(src="B", dst="A", distance=10.0, speed=1.0, road_type="main"),
    ]
    graph = Graph(nodes, roads)
    uniform = {t: 1.0 / 3.0 for t in TrafficState}
    return Scenario(
        nodes=nodes,
        roads=roads,
        responders=[
            Responder(
                responder_id="R1",
                type="Ambulance",
                start_location="A",
                capabilities=frozenset({"First aid"}),
                availability=Availability.AVAILABLE,
                time_until_available=0.0,
            )
        ],
        incidents=[],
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


def _move(target: str = "B", start: float = 10.0) -> Repositioning:
    return Repositioning(
        responder_id="R1",
        target_node=target,
        district=0,
        route=Route(["A", "B"], 10.0, 10.0),
        start_time=start,
        arrival_time=start + 10.0,
        reason="forecast",
        predicted_value=2.5,
    )


def test_write_repositionings_schema_and_determinism(tmp_path: Path) -> None:
    moves = [_move(start=20.0), _move(start=10.0)]
    path = write_repositionings(moves, tmp_path)
    assert path == tmp_path / "repositioning.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert [row["start_time"] for row in payload] == [10.0, 20.0]
    assert set(payload[0]) == {
        "responder_id", "target_node", "district", "route",
        "start_time", "arrival_time", "reason", "predicted_value",
    }
    before = path.read_bytes()
    write_repositionings(moves, tmp_path)
    assert path.read_bytes() == before


def test_write_repositionings_empty_array(tmp_path: Path) -> None:
    path = write_repositionings([], tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == []


def test_move_statistics() -> None:
    result = SimulationResult(
        final_plan=[],
        incident_outcomes={},
        replans=[],
        repositionings=[_move(start=10.0), _move(start=40.0)],
    )
    stats = compute_statistics(result, _scenario())
    assert stats.repositioning_moves == 2
    assert stats.responders_repositioned == 1
    assert stats.total_move_time_s == 20.0
    assert stats.average_move_time_s == 10.0


def test_timeline_formats_reposition_events(tmp_path: Path) -> None:
    timeline = [
        TimelineEvent(time=10.0, kind="shift_start", responder_id="R1"),
        TimelineEvent(
            time=10.0, kind="reposition", responder_id="R1",
            location="B", district=0, start_time=10.0, arrival_time=20.0,
        ),
        TimelineEvent(
            time=20.0, kind="reposition_arrived", responder_id="R1",
            location="B",
        ),
    ]
    content = write_timeline(timeline, tmp_path).read_text(encoding="utf-8")
    assert "SHIFT_START  R1" in content
    assert "REPOSITION  R1 -> district=0 node=B start=   10.00 arrive=   20.00" in content
    assert "REPOSITION_ARRIVED  R1 node=B" in content
