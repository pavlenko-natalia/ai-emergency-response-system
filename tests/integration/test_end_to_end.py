from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from run import main
from src.io.loader import build_scenario


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------

def test_csp_tiny_succeeds(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    rc = main(["--scenario", str(tiny_dir), "--out", str(out)])
    assert rc == 0
    assert (out / "plan.json").exists()
    assert (out / "statistics.txt").exists()

    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert isinstance(plan, list)
    assert len(plan) == len(build_scenario(tiny_dir).incidents)
    for entry in plan:
        assert set(entry.keys()) == {
            "responder_id", "incident_id", "route", "start_time"
        }

    stats = (out / "statistics.txt").read_text(encoding="utf-8")
    assert "7 incidents handled" in stats
    assert "Deadlines met: 100.0%" in stats


def test_greedy_tiny_succeeds(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    rc = main([
        "--scenario", str(tiny_dir),
        "--out", str(out),
        "--allocator", "greedy",
    ])
    assert rc == 0
    assert (out / "plan.json").exists()
    assert (out / "statistics.txt").exists()
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    # Greedy also assigns all 7 on the tiny fixture (no contention).
    assert len(plan) == 7


def test_csp_and_greedy_produce_valid_plans(tiny_dir: Path, tmp_path: Path) -> None:
    """Both allocators must produce plans that pass the internal validator
    (main returns 0 only when validate_plan returns [])."""
    for allocator in ("csp", "greedy"):
        out = tmp_path / allocator
        rc = main([
            "--scenario", str(tiny_dir),
            "--out", str(out),
            "--allocator", allocator,
        ])
        assert rc == 0, f"{allocator} plan failed validation"


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_deterministic_output(tiny_dir: Path, tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    assert main(["--scenario", str(tiny_dir), "--out", str(out1)]) == 0
    assert main(["--scenario", str(tiny_dir), "--out", str(out2)]) == 0
    assert (out1 / "plan.json").read_bytes() == (out2 / "plan.json").read_bytes()
    assert (out1 / "statistics.txt").read_bytes() == \
           (out2 / "statistics.txt").read_bytes()


def test_greedy_deterministic(tiny_dir: Path, tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    assert main([
        "--scenario", str(tiny_dir), "--out", str(out1),
        "--allocator", "greedy",
    ]) == 0
    assert main([
        "--scenario", str(tiny_dir), "--out", str(out2),
        "--allocator", "greedy",
    ]) == 0
    assert (out1 / "plan.json").read_bytes() == (out2 / "plan.json").read_bytes()


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_missing_scenario_exits_2(tmp_path: Path) -> None:
    out = tmp_path / "out"
    rc = main(["--scenario", str(tmp_path / "does_not_exist"), "--out", str(out)])
    assert rc == 2
    # No files should be written when data cannot be loaded.
    assert not (out / "plan.json").exists()
    assert not (out / "statistics.txt").exists()


def test_corrupt_scenario_json_exits_2(tiny_dir: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "city_graph.json").write_text("{not valid json", encoding="utf-8")
    rc = main(["--scenario", str(bad), "--out", str(tmp_path / "out")])
    assert rc == 2


def test_missing_incident_column_exits_2(tiny_dir: Path, tmp_path: Path) -> None:
    bad = tmp_path / "bad"
    shutil.copytree(tiny_dir, bad)
    (bad / "incidents.csv").write_text(
        "incident_id\nI1\n", encoding="utf-8",
    )
    rc = main(["--scenario", str(bad), "--out", str(tmp_path / "out")])
    assert rc == 2


# ---------------------------------------------------------------------------
# Horizon truncation
# ---------------------------------------------------------------------------

def test_horizon_zero_limits_to_t0_incidents(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    rc = main([
        "--scenario", str(tiny_dir),
        "--out", str(out),
        "--horizon", "0",
    ])
    assert rc == 0
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    scenario = build_scenario(tiny_dir)
    t0_ids = {i.incident_id for i in scenario.incidents if i.timestamp == 0}
    assigned_ids = {e["incident_id"] for e in plan}
    # Only incidents visible at t=0 may appear.
    assert assigned_ids.issubset(t0_ids)
    assert len(assigned_ids) >= 1


def test_horizon_before_first_incident_yields_no_plan(
    tiny_dir: Path, tmp_path: Path,
) -> None:
    """With horizon set below the first incident timestamp (-inf impossible),
    use a fixture where the earliest timestamp is positive. On the tiny
    fixture the earliest is 0, so we can't test this without a custom
    scenario. Instead verify the horizon mechanics with `--horizon 0` (which
    is exercised above) and here ensure the flag is wired correctly on a
    scenario with future timestamps."""
    # Copy tiny, bump all timestamps to +100, run with horizon 50.
    bad = tmp_path / "future"
    shutil.copytree(tiny_dir, bad)
    incidents = (bad / "incidents.csv").read_text(encoding="utf-8")
    lines = incidents.splitlines()
    header, *rows = lines
    new_rows = []
    for row in rows:
        cols = row.split(",")
        cols[5] = str(float(cols[5]) + 100.0)  # shift timestamp
        new_rows.append(",".join(cols))
    (bad / "incidents.csv").write_text(
        "\n".join([header, *new_rows]) + "\n", encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = main([
        "--scenario", str(bad),
        "--out", str(out),
        "--horizon", "50",
    ])
    assert rc == 0
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert plan == []


# ---------------------------------------------------------------------------
# Verbose flag and structural invariants
# ---------------------------------------------------------------------------

def test_verbose_flag_runs(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    rc = main([
        "--scenario", str(tiny_dir),
        "--out", str(out),
        "--verbose",
    ])
    assert rc == 0


def test_plan_routes_are_well_formed(tiny_dir: Path, tmp_path: Path) -> None:
    """Structural sanity of the written plan.json: routes end at the incident
    location, responder_ids and incident_ids are known to the scenario."""
    out = tmp_path / "out"
    assert main(["--scenario", str(tiny_dir), "--out", str(out)]) == 0
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    scenario = build_scenario(tiny_dir)
    incident_loc = {i.incident_id: i.location for i in scenario.incidents}
    responder_ids = {r.responder_id for r in scenario.responders}
    for entry in plan:
        assert entry["responder_id"] in responder_ids
        assert entry["incident_id"] in incident_loc
        assert isinstance(entry["route"], list) and entry["route"]
        assert entry["route"][-1] == incident_loc[entry["incident_id"]]


def test_plan_start_times_respect_incident_timestamps(
    tiny_dir: Path, tmp_path: Path,
) -> None:
    """Online-planning invariant, checked on the written plan."""
    out = tmp_path / "out"
    assert main(["--scenario", str(tiny_dir), "--out", str(out)]) == 0
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    scenario = build_scenario(tiny_dir)
    ts = {i.incident_id: i.timestamp for i in scenario.incidents}
    for entry in plan:
        assert entry["start_time"] >= ts[entry["incident_id"]] - 1e-6


# ---------------------------------------------------------------------------
# Allocator flag parsing
# ---------------------------------------------------------------------------

def test_unknown_allocator_rejected_by_argparse(tiny_dir: Path, tmp_path: Path) -> None:
    """argparse rejects unknown values before main() does any work."""
    with pytest.raises(SystemExit) as exc_info:
        main([
            "--scenario", str(tiny_dir),
            "--out", str(tmp_path / "out"),
            "--allocator", "oracle",
        ])
    # argparse exits with code 2 on argument errors.
    assert exc_info.value.code == 2

def test_timeline_written_and_well_formed(tiny_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert main(["--scenario", str(tiny_dir), "--out", str(out)]) == 0
    timeline_path = out / "timeline.txt"
    assert timeline_path.exists()
    content = timeline_path.read_text(encoding="utf-8")
    assert content.startswith("========== TIMELINE ==========")
    assert "INCIDENT_REVEALED" in content
    assert "COMMIT" in content or "ASSIGN" in content


def test_timeline_is_deterministic(tiny_dir: Path, tmp_path: Path) -> None:
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    assert main(["--scenario", str(tiny_dir), "--out", str(out1)]) == 0
    assert main(["--scenario", str(tiny_dir), "--out", str(out2)]) == 0
    assert (out1 / "timeline.txt").read_bytes() == \
           (out2 / "timeline.txt").read_bytes()