"""Loader tests for A2 shifts, multi-skill rows, and optional incidents."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.io.loader import (
    DataError,
    build_scenario,
    incident_from_row,
    load_incidents,
    load_shifts,
)


def test_load_shifts_sorts_and_groups(tmp_path: Path) -> None:
    path = tmp_path / "shifts.csv"
    path.write_text(
        "responder_id,shift_start,shift_end\n"
        "R1,100,200\n"
        "R1,0,50\n"
        "R2,10,20\n",
        encoding="utf-8",
    )
    shifts = load_shifts(path)
    assert [(s.start, s.end) for s in shifts["R1"]] == [(0.0, 50.0), (100.0, 200.0)]
    assert [(s.start, s.end) for s in shifts["R2"]] == [(10.0, 20.0)]


def test_load_shifts_rejects_overlap(tmp_path: Path) -> None:
    path = tmp_path / "shifts.csv"
    path.write_text(
        "responder_id,shift_start,shift_end\n"
        "R1,0,100\n"
        "R1,50,150\n",
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="overlapping shifts"):
        load_shifts(path)


def test_build_scenario_attaches_shifts(a2_tiny_dir: Path) -> None:
    scenario = build_scenario(a2_tiny_dir)
    responders = {r.responder_id: r for r in scenario.responders}
    assert [(s.start, s.end) for s in responders["R1"].shift_intervals] == [
        (0.0, 100.0),
        (200.0, 1000.0),
    ]
    assert not responders["R1"].is_on_duty(150.0)
    assert responders["R2"].is_on_duty(50.0)


def test_legacy_tiny_fixture_has_no_shifts(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    assert all(r.shift_intervals == () for r in scenario.responders)
    assert all(r.is_on_duty(123.0) for r in scenario.responders)


def test_shifts_for_unknown_responder_fail(tmp_path: Path, tiny_dir: Path) -> None:
    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "shifts.csv").write_text(
        "responder_id,shift_start,shift_end\nR99,0,10\n", encoding="utf-8"
    )
    with pytest.raises(DataError, match="unknown responder"):
        build_scenario(bad)


def test_missing_incidents_can_be_allowed(tmp_path: Path, tiny_dir: Path) -> None:
    city_only = tmp_path / "city_only"
    city_only.mkdir()
    for name in (
        "city_graph.json",
        "responders.csv",
        "road_reports.csv",
        "observed_traffic.csv",
        "road_probabilities.json",
        "traffic_probabilities.json",
    ):
        shutil.copyfile(tiny_dir / name, city_only / name)
    scenario = build_scenario(city_only, require_incidents=False)
    assert scenario.incidents == []
    with pytest.raises(DataError):
        build_scenario(city_only)


def test_incident_from_row_matches_csv_parser(tiny_dir: Path) -> None:
    incidents = load_incidents(tiny_dir / "incidents.csv")
    first = incidents[0]
    row = {
        "incident_id": first.incident_id,
        "location": first.location,
        "priority": first.priority.value,
        "deadline": str(first.deadline),
        "required_capability": first.required_capability,
        "timestamp": str(first.timestamp),
        "time_required": str(first.time_required),
    }
    assert incident_from_row(row) == first
