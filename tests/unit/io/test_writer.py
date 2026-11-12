"""Unit tests for src.io.writer (Stage 13)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.domain.entities import (
    Incident,
    Node,
    Priority,
    Road,
    RoadStatus,
    TrafficState,
)
from src.domain.graph import Graph
from src.domain.scenario import HMMParameters, RoadProbabilityTables, Scenario
from src.io.loader import build_scenario
from src.io.writer import (
    Statistics,
    compute_statistics,
    write_plan,
    write_statistics,
)
from src.planning.allocation import ConstraintAllocator
from src.planning.routing import Route, UcsRouter
from src.planning.schedule import Assignment
from src.planning.travel_time import build_edge_cost_model
from src.simulation.engine import (
    IncidentOutcome,
    SimulationEngine,
    SimulationResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_UNIFORM_TRAFFIC = {t: 1.0 / 3.0 for t in TrafficState}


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


def _scenario_for_stats(incidents: list[Incident]) -> Scenario:
    g = _linear_graph()
    return Scenario(
        nodes=list(g.nodes_iter()),
        roads=[],
        responders=[],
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
            initial=dict(_UNIFORM_TRAFFIC),
            transition={s: dict(_UNIFORM_TRAFFIC) for s in TrafficState},
            emission={s: dict(_UNIFORM_TRAFFIC) for s in TrafficState},
        ),
        graph=g,
    )


def _incident(
    iid: str,
    loc: str = "B",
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


def _mk_assignment(
    rid: str, iid: str, path: list[str], start: float, arrive: float
) -> Assignment:
    return Assignment(
        responder_id=rid,
        incident_id=iid,
        route=Route(
            path=list(path),
            total_time=arrive - start,
            total_distance=0.0,
        ),
        start_time=start,
        arrival_time=arrive,
        busy_until=arrive + 10.0,
    )


# ---------------------------------------------------------------------------
# plan.json
# ---------------------------------------------------------------------------

def test_write_plan_creates_file(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B"], 0.0, 10.0)
    path = write_plan([a], tmp_path)
    assert path == tmp_path / "plan.json"
    assert path.exists()


def test_write_plan_creates_out_dir(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B"], 0.0, 10.0)
    nested = tmp_path / "a" / "b" / "c"
    path = write_plan([a], nested)
    assert path.exists()


def test_write_plan_structure(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B", "C"], 5.0, 25.0)
    path = write_plan([a], tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == [
        {
            "responder_id": "R1",
            "incident_id": "I1",
            "route": ["A", "B", "C"],
            "start_time": 5.0,
        }
    ]


def test_write_plan_only_required_fields(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B"], 0.0, 10.0)
    path = write_plan([a], tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    for entry in data:
        assert set(entry.keys()) == {
            "responder_id", "incident_id", "route", "start_time"
        }


def test_write_plan_route_is_list_of_strings(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B", "C"], 0.0, 10.0)
    path = write_plan([a], tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data[0]["route"], list)
    assert all(isinstance(x, str) for x in data[0]["route"])


def test_write_plan_empty(tmp_path: Path) -> None:
    path = write_plan([], tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == []


def test_write_plan_sorted_by_start_responder_incident(tmp_path: Path) -> None:
    a_late = _mk_assignment("R1", "I1", ["A", "B"], 100.0, 110.0)
    a_early = _mk_assignment("R2", "I2", ["A", "B"], 5.0, 15.0)
    a_mid = _mk_assignment("R1", "I3", ["A", "B"], 50.0, 60.0)
    path = write_plan([a_late, a_mid, a_early], tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["incident_id"] for entry in data] == ["I2", "I3", "I1"]


def test_write_plan_tie_break_by_responder_then_incident(tmp_path: Path) -> None:
    a = _mk_assignment("R2", "I1", ["A", "B"], 0.0, 10.0)
    b = _mk_assignment("R1", "I2", ["A", "B"], 0.0, 10.0)
    c = _mk_assignment("R1", "I1", ["A", "B"], 0.0, 10.0)
    path = write_plan([a, b, c], tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [(d["responder_id"], d["incident_id"]) for d in data] == [
        ("R1", "I1"), ("R1", "I2"), ("R2", "I1"),
    ]


def test_write_plan_is_deterministic(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B"], 5.0, 25.0)
    b = _mk_assignment("R2", "I2", ["C", "D"], 10.0, 30.0)
    path1 = tmp_path / "run1"
    path2 = tmp_path / "run2"
    write_plan([a, b], path1)
    write_plan([a, b], path2)
    assert (path1 / "plan.json").read_bytes() == (path2 / "plan.json").read_bytes()


def test_write_plan_does_not_mutate_input(tmp_path: Path) -> None:
    a = _mk_assignment("R1", "I1", ["A", "B"], 5.0, 25.0)
    b = _mk_assignment("R2", "I2", ["C", "D"], 0.0, 20.0)
    original = [a, b]
    write_plan(original, tmp_path)
    assert original == [a, b]


# ---------------------------------------------------------------------------
# compute_statistics — synthetic SimulationResult
# ---------------------------------------------------------------------------

def _synthetic_result_and_scenario():
    """4 incidents: I1 on-time completed, I2 late completed,
    I3 in-progress, I4 unhandled (never revealed).

    Responders: R1 serves I1 and I2, R2 serves I3 (in-progress).
    """
    incidents = [
        _incident("I1", loc="A", ts=0.0, deadline=100.0),
        _incident("I2", loc="B", ts=0.0, deadline=50.0),
        _incident("I3", loc="C", ts=0.0, deadline=500.0),
        _incident("I4", loc="D", ts=1000.0, deadline=2000.0),
    ]
    scenario = _scenario_for_stats(incidents)
    a1 = _mk_assignment("R1", "I1", ["A", "B"], 0.0, 20.0)   # on time
    a2 = _mk_assignment("R1", "I2", ["B", "C"], 20.0, 100.0) # late (arrive 100 > 50)
    a3 = _mk_assignment("R2", "I3", ["A", "C"], 0.0, 30.0)   # in_progress at horizon
    result = SimulationResult(
        final_plan=[a1, a2, a3],
        incident_outcomes={
            "I1": IncidentOutcome("I1", "completed", 20.0, True),
            "I2": IncidentOutcome("I2", "completed", 100.0, False),
            "I3": IncidentOutcome("I3", "in_progress", 30.0, True),
            "I4": IncidentOutcome("I4", "unhandled", None, None),
        },
        replans=[],
    )
    return result, scenario


def test_compute_statistics_handled_count() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    assert stats.incidents_handled == 2


def test_compute_statistics_responders_used() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    # R1 (I1, I2) and R2 (I3) both appear → 2 used.
    assert stats.responders_used == 2


def test_compute_statistics_average_response_time() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    # Completed: I1 (arrive 20, ts 0) → 20; I2 (arrive 100, ts 0) → 100.
    # I3 is in_progress → not counted.
    assert stats.average_response_time_s == pytest.approx(60.0)


def test_compute_statistics_deadline_pct_completed() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    # 1 of 2 completed on time → 50%.
    assert stats.deadlines_met_completed_pct == pytest.approx(50.0)
    assert stats.on_time_completed == 1


def test_compute_statistics_deadline_pct_all() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    # 1 of 4 total on time → 25%.
    assert stats.deadlines_met_all_pct == pytest.approx(25.0)


def test_compute_statistics_incident_breakdown() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    assert stats.incidents_in_scenario == 4
    assert stats.incidents_in_progress == 1
    assert stats.incidents_unhandled == 1
    assert stats.completed_ids == ("I1", "I2")
    assert stats.in_progress_ids == ("I3",)
    assert stats.unhandled_ids == ("I4",)


def test_compute_statistics_returns_statistics_dataclass() -> None:
    result, scenario = _synthetic_result_and_scenario()
    stats = compute_statistics(result, scenario)
    assert isinstance(stats, Statistics)


# ---------------------------------------------------------------------------
# compute_statistics — empty / degenerate inputs
# ---------------------------------------------------------------------------

def test_compute_statistics_no_incidents() -> None:
    scenario = _scenario_for_stats([])
    result = SimulationResult(
        final_plan=[], incident_outcomes={}, replans=[],
    )
    stats = compute_statistics(result, scenario)
    assert stats.incidents_handled == 0
    assert stats.responders_used == 0
    assert stats.average_response_time_s == 0.0
    assert stats.deadlines_met_completed_pct == 0.0
    assert stats.deadlines_met_all_pct == 0.0


def test_compute_statistics_all_unhandled() -> None:
    incidents = [_incident("I1", ts=0.0), _incident("I2", ts=0.0)]
    scenario = _scenario_for_stats(incidents)
    result = SimulationResult(
        final_plan=[],
        incident_outcomes={
            "I1": IncidentOutcome("I1", "unhandled", None, None),
            "I2": IncidentOutcome("I2", "unhandled", None, None),
        },
        replans=[],
    )
    stats = compute_statistics(result, scenario)
    assert stats.incidents_handled == 0
    assert stats.incidents_unhandled == 2
    assert stats.average_response_time_s == 0.0
    # Avoid division by zero.
    assert stats.deadlines_met_completed_pct == 0.0
    assert stats.deadlines_met_all_pct == 0.0


def test_compute_statistics_raises_on_unknown_incident_in_plan() -> None:
    """If final_plan references a completed incident not in scenario, raise."""
    incidents = [_incident("I1")]
    scenario = _scenario_for_stats(incidents)
    bogus = _mk_assignment("R1", "NOPE", ["A", "B"], 0.0, 10.0)
    result = SimulationResult(
        final_plan=[bogus],
        incident_outcomes={"NOPE": IncidentOutcome("NOPE", "completed", 10.0, True)},
        replans=[],
    )
    with pytest.raises(KeyError):
        compute_statistics(result, scenario)


# ---------------------------------------------------------------------------
# statistics.txt — format
# ---------------------------------------------------------------------------

_PRIMARY_RE = re.compile(
    r"^(\d+) incidents handled\n"
    r"(\d+) responders used\n"
    r"Average response time: (\d+\.\d) s\n"
    r"Deadlines met: (\d+\.\d)%\n",
    re.MULTILINE,
)


def test_write_statistics_primary_format(tmp_path: Path) -> None:
    result, scenario = _synthetic_result_and_scenario()
    path = write_statistics(result, scenario, tmp_path)
    content = path.read_text(encoding="utf-8")
    m = _PRIMARY_RE.match(content)
    assert m is not None, f"primary block not found in:\n{content!r}"
    assert m.group(1) == "2"    # incidents handled
    assert m.group(2) == "2"    # responders used
    assert m.group(3) == "60.0"  # avg response time
    assert m.group(4) == "25.0"


def test_write_statistics_details_block(tmp_path: Path) -> None:
    result, scenario = _synthetic_result_and_scenario()
    path = write_statistics(result, scenario, tmp_path)
    content = path.read_text(encoding="utf-8")
    assert "--- details ---" in content
    assert "Time unit: seconds" in content
    assert "Incidents in scenario: 4" in content
    assert "Completed: 2" in content
    assert "In progress at horizon: 1" in content
    assert "Unhandled (revealed, unassignable): 1" in content
    assert "Never revealed before horizon: 0" in content
    assert "Deadline status (completed only): 1/2 (50.0%)" in content
    assert "Deadline status (all incidents): 1/4 (25.0%)" in content
    assert "Unhandled incident IDs: I4" in content
    assert "In-progress incident IDs: I3" in content


def test_write_statistics_zero_completed(tmp_path: Path) -> None:
    """Degenerate case: 0 completed incidents must print 0.0 not NaN."""
    incidents = [_incident("I1")]
    scenario = _scenario_for_stats(incidents)
    result = SimulationResult(
        final_plan=[],
        incident_outcomes={"I1": IncidentOutcome("I1", "unhandled", None, None)},
        replans=[],
    )
    path = write_statistics(result, scenario, tmp_path)
    content = path.read_text(encoding="utf-8")
    assert "0 incidents handled" in content
    assert "Average response time: 0.0 s" in content
    assert "Deadlines met: 0.0%" in content
    assert "nan" not in content.lower()


def test_write_statistics_creates_out_dir(tmp_path: Path) -> None:
    result, scenario = _synthetic_result_and_scenario()
    nested = tmp_path / "x" / "y"
    path = write_statistics(result, scenario, nested)
    assert path.exists()


def test_write_statistics_is_deterministic(tmp_path: Path) -> None:
    result, scenario = _synthetic_result_and_scenario()
    path1 = tmp_path / "run1"
    path2 = tmp_path / "run2"
    write_statistics(result, scenario, path1)
    write_statistics(result, scenario, path2)
    assert (path1 / "statistics.txt").read_bytes() == (
        path2 / "statistics.txt"
    ).read_bytes()


# ---------------------------------------------------------------------------
# Integration: real SimulationEngine on the tiny fixture
# ---------------------------------------------------------------------------

def test_end_to_end_tiny_fixture(tiny_dir: Path, tmp_path: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    router = UcsRouter(scenario.graph)
    alloc = ConstraintAllocator(scenario, cost, router)
    result = SimulationEngine(scenario, alloc, cost, router).run()

    plan_path = write_plan(result.final_plan, tmp_path)
    stats_path = write_statistics(result, scenario, tmp_path)

    # plan.json is parseable and has the expected structure.
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    assert isinstance(plan_data, list)
    for entry in plan_data:
        assert set(entry.keys()) == {
            "responder_id", "incident_id", "route", "start_time"
        }
        assert isinstance(entry["start_time"], (float, int))
        assert isinstance(entry["route"], list)

    # statistics.txt matches the primary format.
    stats_text = stats_path.read_text(encoding="utf-8")
    assert _PRIMARY_RE.match(stats_text) is not None
    # On the tiny fixture the online engine completes everything.
    stats = compute_statistics(result, scenario)
    assert stats.incidents_handled == len(scenario.incidents)
    assert stats.incidents_in_progress == 0
    assert stats.incidents_unhandled == 0
    assert stats.deadlines_met_completed_pct == pytest.approx(100.0)

def test_compute_statistics_revealed_pct_excludes_never_revealed() -> None:
    """The 'revealed within horizon' denominator excludes never-revealed
    incidents, unlike the 'all incidents' denominator."""
    incidents = [
        _incident("I1", loc="A", ts=0.0, deadline=100.0),
        _incident("I2", loc="B", ts=0.0, deadline=100.0),
        _incident("I3", loc="C", ts=99999.0),          # never revealed
    ]
    scenario = _scenario_for_stats(incidents)
    result = SimulationResult(
        final_plan=[_mk_assignment("R1", "I1", ["A", "B"], 0.0, 20.0)],
        incident_outcomes={
            "I1": IncidentOutcome("I1", "completed", 20.0, True),
            "I2": IncidentOutcome("I2", "unhandled", None, None),
            "I3": IncidentOutcome("I3", "never_revealed", None, None),
        },
        replans=[],
    )
    stats = compute_statistics(result, scenario)
    # completed-only: 1/1 = 100 %
    assert stats.deadlines_met_completed_pct == pytest.approx(100.0)
    # all incidents: 1/3 = 33.3 %
    assert stats.deadlines_met_all_pct == pytest.approx(100.0 / 3.0)
    # revealed only: 1/2 = 50 %  — I3 excluded
    assert stats.deadlines_met_revealed_pct == pytest.approx(50.0)
    # The two buckets are distinct.
    assert stats.incidents_unhandled == 1
    assert stats.incidents_never_revealed == 1

# ---------------------------------------------------------------------------
# timeline.txt
# ---------------------------------------------------------------------------

def _synthetic_timeline() -> list:
    from src.simulation.engine import TimelineEvent
    return [
        TimelineEvent(
            time=0.0, kind="incident_revealed",
            incident_id="I1", priority="Critical",
            location="N1", deadline=800.0,
        ),
        TimelineEvent(
            time=0.0, kind="assign",
            responder_id="R1", incident_id="I1",
            start_time=0.0, arrival_time=28.9, deadline_met=True,
            route=("H1", "N4", "N1"),
        ),
        TimelineEvent(
            time=60.0, kind="incident_revealed",
            incident_id="I2", priority="High",
            location="N7", deadline=900.0,
        ),
        TimelineEvent(
            time=60.0, kind="commit",
            responder_id="R1", incident_id="I1",
            start_time=0.0, arrival_time=28.9, deadline_met=True,
        ),
        TimelineEvent(
            time=60.0, kind="unassigned",
            incident_id="I5",
            reason="required_capability='Pumping operations'",
            location="N5",
        ),
    ]


def test_write_timeline_creates_file(tmp_path: Path) -> None:
    from src.io.writer import write_timeline
    path = write_timeline(_synthetic_timeline(), tmp_path)
    assert path == tmp_path / "timeline.txt"
    assert path.exists()


def test_write_timeline_header(tmp_path: Path) -> None:
    from src.io.writer import write_timeline
    content = write_timeline(_synthetic_timeline(), tmp_path).read_text(
        encoding="utf-8"
    )
    assert content.startswith("========== TIMELINE ==========")
    assert "All times in seconds." in content


def test_write_timeline_groups_by_time(tmp_path: Path) -> None:
    from src.io.writer import write_timeline
    content = write_timeline(_synthetic_timeline(), tmp_path).read_text(
        encoding="utf-8"
    )
    assert "--- t=0.00 ---" in content
    assert "--- t=60.00 ---" in content


def test_write_timeline_event_formats(tmp_path: Path) -> None:
    from src.io.writer import write_timeline
    content = write_timeline(_synthetic_timeline(), tmp_path).read_text(
        encoding="utf-8"
    )
    assert "INCIDENT_REVEALED  I1" in content
    assert "ASSIGN   R1    -> I1" in content
    assert "on time" in content
    assert "COMMIT   R1    -> I1" in content
    assert "UNASSIGNED  I5" in content


def test_write_timeline_creates_out_dir(tmp_path: Path) -> None:
    from src.io.writer import write_timeline
    nested = tmp_path / "a" / "b"
    assert write_timeline(_synthetic_timeline(), nested).exists()


def test_write_timeline_empty(tmp_path: Path) -> None:
    from src.io.writer import write_timeline
    content = write_timeline([], tmp_path).read_text(encoding="utf-8")
    assert "========== TIMELINE ==========" in content
    assert "--- t=" not in content