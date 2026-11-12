"""Unit tests for src.io.loader (Stage 2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.domain.entities import (
    Availability,
    Priority,
    ReportSource,
    RoadStatus,
    TrafficState,
    Weather,
)
from src.io.loader import (
    DataError,
    build_scenario,
    load_city_graph,
    load_incidents,
    load_observed_traffic,
    load_responders,
    load_road_probabilities,
    load_road_reports,
    load_scenario,
    load_traffic_probabilities,
)


# ---------------------------------------------------------------------------
# Happy path against the tiny fixture
# ---------------------------------------------------------------------------

def test_load_city_graph_counts(tiny_dir: Path) -> None:
    nodes, roads = load_city_graph(tiny_dir / "city_graph.json")
    assert len(nodes) == 12
    assert len(roads) == 30
    assert {n.id for n in nodes} == {
        "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "H1", "H2"
    }


def test_load_city_graph_road_attributes(tiny_dir: Path) -> None:
    _, roads = load_city_graph(tiny_dir / "city_graph.json")
    by_key = {(r.src, r.dst): r for r in roads}
    r = by_key[("N1", "N4")]
    assert r.distance == 284.0
    assert r.speed == 30.0
    assert r.road_type == "main"
    # Reverse direction exists with same attributes
    assert by_key[("N4", "N1")].distance == 284.0


def test_load_responders(tiny_dir: Path) -> None:
    responders = load_responders(tiny_dir / "responders.csv")
    assert len(responders) == 4
    r1 = next(r for r in responders if r.responder_id == "R1")
    assert r1.type == "FireTruck"
    assert r1.start_location == "N1"
    assert r1.capabilities == frozenset({"Fire suppression", "Rescue"})
    assert r1.availability is Availability.AVAILABLE
    assert r1.time_until_available == 0.0
    r4 = next(r for r in responders if r.responder_id == "R4")
    assert r4.availability is Availability.BUSY
    assert r4.time_until_available == 10.0


def test_load_incidents(tiny_dir: Path) -> None:
    incidents = load_incidents(tiny_dir / "incidents.csv")
    assert len(incidents) == 7
    i1 = next(i for i in incidents if i.incident_id == "I1")
    assert i1.location == "N4"
    assert i1.priority is Priority.HIGH
    assert i1.deadline == 80.0
    assert i1.required_capability == "Medical emergency"
    assert i1.timestamp == 0.0
    assert i1.time_required == 10.0


def test_load_road_reports(tiny_dir: Path) -> None:
    reports = load_road_reports(tiny_dir / "road_reports.csv")
    assert len(reports) == 18
    first = reports[0]
    assert first.src == "N1" and first.dst == "N2"
    assert first.weather is Weather.RAIN
    assert first.source is ReportSource.CITIZEN
    assert first.reported_status is RoadStatus.BLOCKED


def test_load_road_probabilities(tiny_dir: Path) -> None:
    cpt = load_road_probabilities(tiny_dir / "road_probabilities.json")
    assert cpt.weather_prior[Weather.RAIN] == 0.30
    assert cpt.status_given_weather[Weather.STORM][RoadStatus.BLOCKED] == 0.50
    assert cpt.citizen[RoadStatus.BLOCKED][RoadStatus.BLOCKED] == 0.70
    assert cpt.police[RoadStatus.CONGESTED][RoadStatus.CONGESTED] == 0.84
    assert cpt.sensor[RoadStatus.OPEN][RoadStatus.OPEN] == 0.88


def test_load_traffic_probabilities(tiny_dir: Path) -> None:
    params = load_traffic_probabilities(tiny_dir / "traffic_probabilities.json")
    assert params.initial[TrafficState.LOW] == 0.60
    assert params.transition[TrafficState.HIGH][TrafficState.HIGH] == 0.75
    assert params.emission[TrafficState.LOW][TrafficState.LOW] == 0.85


def test_load_observed_traffic(tiny_dir: Path) -> None:
    obs = load_observed_traffic(tiny_dir / "observed_traffic.csv")
    assert set(obs) == {("H2", "N8"), ("N9", "N7"), ("N9", "N2")}
    assert obs[("H2", "N8")] == [
        TrafficState.LOW, TrafficState.MEDIUM, TrafficState.HIGH,
        TrafficState.MEDIUM, TrafficState.HIGH,
    ]
    assert obs[("N9", "N2")] == [
        TrafficState.MEDIUM, TrafficState.LOW, TrafficState.LOW,
        TrafficState.MEDIUM, TrafficState.HIGH,
    ]


def test_load_scenario_full(tiny_dir: Path) -> None:
    s = load_scenario(tiny_dir)
    assert len(s.nodes) == 12
    assert len(s.roads) == 30
    assert len(s.responders) == 4
    assert len(s.incidents) == 7
    assert len(s.road_reports) == 18
    assert len(s.observed_traffic) == 3
    assert s.road_cpt.weather_prior[Weather.RAIN] == 0.30
    assert s.hmm.initial[TrafficState.LOW] == 0.60


# ---------------------------------------------------------------------------
# Ordering: observation_nr is a sequence index, not a timestamp
# ---------------------------------------------------------------------------

def test_observed_traffic_sorted_by_observation_nr(tmp_path: Path) -> None:
    csv_text = (
        "observation_nr,from,to,traffic_observation\n"
        "3,A,B,High\n"
        "1,A,B,Low\n"
        "2,A,B,Medium\n"
    )
    path = tmp_path / "obs.csv"
    path.write_text(csv_text, encoding="utf-8")
    result = load_observed_traffic(path)
    assert result[("A", "B")] == [
        TrafficState.LOW, TrafficState.MEDIUM, TrafficState.HIGH,
    ]


def test_observed_traffic_duplicate_seq_raises(tmp_path: Path) -> None:
    csv_text = (
        "observation_nr,from,to,traffic_observation\n"
        "1,A,B,Low\n"
        "1,A,B,High\n"
    )
    path = tmp_path / "obs.csv"
    path.write_text(csv_text, encoding="utf-8")
    with pytest.raises(DataError, match="duplicate observation_nr"):
        load_observed_traffic(path)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_empty_incidents_csv(tmp_path: Path) -> None:
    path = tmp_path / "incidents.csv"
    path.write_text(
        "incident_id,location,priority,deadline,"
        "required_capability,timestamp,time_required\n",
        encoding="utf-8",
    )
    assert load_incidents(path) == []


def test_empty_observed_traffic(tmp_path: Path) -> None:
    path = tmp_path / "obs.csv"
    path.write_text(
        "observation_nr,from,to,traffic_observation\n", encoding="utf-8"
    )
    assert load_observed_traffic(path) == {}


# ---------------------------------------------------------------------------
# Failure modes
# ---------------------------------------------------------------------------

def test_missing_file_raises_DataError(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="missing file"):
        load_incidents(tmp_path / "does_not_exist.csv")


def test_missing_field_raises_DataError(tmp_path: Path) -> None:
    path = tmp_path / "incidents.csv"
    path.write_text(
        "incident_id,location,priority,deadline,"
        "required_capability,timestamp,time_required\n"
        "I1,N1,Critical,100,Medical emergency,0\n",  # time_required missing
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="time_required"):
        load_incidents(path)


def test_bad_priority_raises_DataError(tmp_path: Path) -> None:
    path = tmp_path / "incidents.csv"
    path.write_text(
        "incident_id,location,priority,deadline,"
        "required_capability,timestamp,time_required\n"
        "I1,N1,Urgent,100,Medical emergency,0,10\n",
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="Urgent"):
        load_incidents(path)


def test_duplicate_edge_raises_DataError(tmp_path: Path) -> None:
    graph = {
        "nodes": [
            {"id": "A", "name": "A", "x": 0, "y": 0, "type": "normal"},
            {"id": "B", "name": "B", "x": 1, "y": 1, "type": "normal"},
        ],
        "roads": [
            {"from": "A", "to": "B", "distance": 1, "speed": 1, "road_type": "main"},
            {"from": "A", "to": "B", "distance": 2, "speed": 1, "road_type": "main"},
        ],
    }
    path = tmp_path / "city_graph.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(DataError, match="duplicate edge"):
        load_city_graph(path)


def test_probability_row_not_summing_to_one_raises(tmp_path: Path) -> None:
    bad = {
        "weather_prior": {"Clear": 0.50, "Rain": 0.40, "Storm": 0.20},  # 1.10
        "road_status_given_weather": {
            "Clear": {"Open": 1.0, "Congested": 0.0, "Blocked": 0.0},
            "Rain":  {"Open": 1.0, "Congested": 0.0, "Blocked": 0.0},
            "Storm": {"Open": 1.0, "Congested": 0.0, "Blocked": 0.0},
        },
        "citizen_report": {
            s: {s2: (1.0 if s == s2 else 0.0) for s2 in ("Open", "Congested", "Blocked")}
            for s in ("Open", "Congested", "Blocked")
        },
        "police_report": {
            s: {s2: (1.0 if s == s2 else 0.0) for s2 in ("Open", "Congested", "Blocked")}
            for s in ("Open", "Congested", "Blocked")
        },
        "sensor_report": {
            s: {s2: (1.0 if s == s2 else 0.0) for s2 in ("Open", "Congested", "Blocked")}
            for s in ("Open", "Congested", "Blocked")
        },
    }
    path = tmp_path / "road_prob.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(DataError, match="sum to"):
        load_road_probabilities(path)


def test_missing_weather_in_cpt_raises(tmp_path: Path) -> None:
    cpt = {
        "weather_prior": {"Clear": 0.5, "Rain": 0.3, "Storm": 0.2},
        "road_status_given_weather": {
            "Clear": {"Open": 1.0, "Congested": 0.0, "Blocked": 0.0},
            "Rain":  {"Open": 1.0, "Congested": 0.0, "Blocked": 0.0},
            # Storm missing
        },
        "citizen_report": {
            s: {s2: (1.0 if s == s2 else 0.0) for s2 in ("Open", "Congested", "Blocked")}
            for s in ("Open", "Congested", "Blocked")
        },
        "police_report": {
            s: {s2: (1.0 if s == s2 else 0.0) for s2 in ("Open", "Congested", "Blocked")}
            for s in ("Open", "Congested", "Blocked")
        },
        "sensor_report": {
            s: {s2: (1.0 if s == s2 else 0.0) for s2 in ("Open", "Congested", "Blocked")}
            for s in ("Open", "Congested", "Blocked")
        },
    }
    path = tmp_path / "road_prob.json"
    path.write_text(json.dumps(cpt), encoding="utf-8")
    with pytest.raises(DataError, match="Storm"):
        load_road_probabilities(path)


def test_not_a_directory_raises_DataError(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="not a directory"):
        load_scenario(tmp_path / "nope")


def test_scenario_with_missing_component_reports_path(tmp_path: Path) -> None:
    # Directory exists but empty → first file to fail should be reported.
    with pytest.raises(DataError, match="city_graph.json"):
        load_scenario(tmp_path)

# ---------------------------------------------------------------------------
# Stage 3 additions: graph attachment + build_scenario validation
# ---------------------------------------------------------------------------

def test_load_scenario_includes_graph(tiny_dir: Path) -> None:
    s = load_scenario(tiny_dir)
    assert s.graph.nodes_count() == 12
    assert s.graph.edges_count() == 30
    assert s.graph.max_speed() == 30.0
    assert s.graph.road("N1", "N4") is not None


def test_build_scenario_on_tiny_fixture(tiny_dir: Path) -> None:
    s = build_scenario(tiny_dir)
    # Same data as load_scenario, plus validation guarantees.
    assert s.graph.validate() == []
    assert len(s.incidents) == 7
    assert len(s.responders) == 4


def test_build_scenario_flags_unknown_incident_location(
    tiny_dir: Path, tmp_path: Path
) -> None:
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "incidents.csv").write_text(
        "incident_id,location,priority,deadline,"
        "required_capability,timestamp,time_required\n"
        "I1,UNKNOWN,Critical,100,Medical emergency,0,10\n",
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="unknown location 'UNKNOWN'"):
        build_scenario(bad)


def test_build_scenario_flags_unknown_responder_location(
    tiny_dir: Path, tmp_path: Path
) -> None:
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "responders.csv").write_text(
        "responder_id,type,start_location,capabilities,availability,time_until_available\n"
        "R1,Ambulance,UNKNOWN,Medical emergency,Available,0\n",
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="responder 'R1' at unknown location 'UNKNOWN'"):
        build_scenario(bad)

def test_build_scenario_warns_on_unknown_road_report_edge(
    tiny_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    import shutil

    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "road_reports.csv").write_text(
        "from,to,weather,source,reported_status\n"
        "H1,H2,Rain,Citizen,Blocked\n",   # H1–H2 is not a road
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="src.io.loader"):
        s = build_scenario(bad)  # does NOT raise

    # Warning was emitted for the specific unknown edge.
    assert any(
        "unknown edge" in r.message and "'H1'" in r.message and "'H2'" in r.message
        for r in caplog.records
    )
    # Reports are preserved verbatim — Stage 4 decides what to do with them.
    assert len(s.road_reports) == 1
    assert s.road_reports[0].src == "H1"


def test_build_scenario_warns_on_unknown_observed_traffic_edge(
    tiny_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging
    import shutil

    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "observed_traffic.csv").write_text(
        "observation_nr,from,to,traffic_observation\n"
        "1,H1,H2,Low\n",   # H1–H2 is not a road
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="src.io.loader"):
        s = build_scenario(bad)  # does NOT raise

    assert any(
        "unknown edge" in r.message and "'H1'" in r.message and "'H2'" in r.message
        for r in caplog.records
    )
    # Observations are preserved verbatim — Stage 6 decides what to do.
    assert ("H1", "H2") in s.observed_traffic

def test_build_scenario_accumulates_multiple_problems(
    tiny_dir: Path, tmp_path: Path
) -> None:
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "incidents.csv").write_text(
        "incident_id,location,priority,deadline,"
        "required_capability,timestamp,time_required\n"
        "I1,X,Critical,100,Medical emergency,0,10\n"
        "I2,Y,High,100,First aid,0,10\n",
        encoding="utf-8",
    )
    with pytest.raises(DataError) as exc_info:
        build_scenario(bad)
    msg = str(exc_info.value)
    assert "'X'" in msg and "'Y'" in msg