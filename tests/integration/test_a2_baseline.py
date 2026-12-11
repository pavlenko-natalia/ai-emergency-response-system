"""A2 baseline regression: shifts, multi-skill, and generator feed."""
from __future__ import annotations

import json
from pathlib import Path

from src.io.loader import build_scenario
from src.io.writer import write_plan
from src.planning.allocation import ConstraintAllocator
from src.planning.routing import AStarRouter
from src.planning.travel_time import build_edge_cost_model
from src.simulation.engine import SimulationConfig, SimulationEngine
from src.simulation.feed import GeneratorIncidentFeed
from src.validation.plan_validator import validate_plan


def _run_static(scenario):
    cost = build_edge_cost_model(scenario)
    router = AStarRouter(scenario.graph)
    allocator = ConstraintAllocator(scenario, cost, router)
    result = SimulationEngine(
        scenario, allocator, cost, router,
        cfg=SimulationConfig(horizon=10_000.0),
    ).run()
    return result, cost


def test_a2_tiny_static_plan_respects_shifts_and_skills(
    a2_tiny_dir: Path, tmp_path: Path
) -> None:
    scenario = build_scenario(a2_tiny_dir)
    assert any(r.shift_intervals for r in scenario.responders)
    assert any(
        len(i.required_capabilities) > 1 for i in scenario.incidents
    )

    result, cost = _run_static(scenario)
    assert result.final_plan

    violations = validate_plan(
        result.final_plan,
        scenario,
        cost,
        incidents=result.incident_universe,
    )
    assert violations == []

    responders = {r.responder_id: r for r in scenario.responders}
    incidents = {i.incident_id: i for i in scenario.incidents}
    for assignment in result.final_plan:
        responder = responders[assignment.responder_id]
        incident = incidents[assignment.incident_id]
        assert responder.is_on_duty(assignment.start_time)
        assert incident.required_capabilities <= responder.capabilities

    # Repeatable output.
    first = write_plan(result.final_plan, tmp_path / "a")
    second_result, _ = _run_static(build_scenario(a2_tiny_dir))
    second = write_plan(second_result.final_plan, tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()

    payload = json.loads(first.read_text(encoding="utf-8"))
    assert set(payload[0]) == {
        "responder_id", "incident_id", "route", "start_time"
    }


def test_generator_day_runs_online_and_validates(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    generator_dir = root / "Assignment_2_Emergency_Response"
    city = generator_dir / "city"
    if not (generator_dir / "incident_generator.py").is_file():
        return

    scenario = build_scenario(city, require_incidents=False)
    cost = build_edge_cost_model(scenario)
    router = AStarRouter(scenario.graph)
    allocator = ConstraintAllocator(scenario, cost, router)

    def run_once():
        feed = GeneratorIncidentFeed(
            seed=42,
            day=0,
            split="training",
            horizon=600.0,
            generator_dir=generator_dir,
        )
        engine = SimulationEngine(
            scenario, allocator, cost, router,
            cfg=SimulationConfig(horizon=600.0),
            feed=feed,
        )
        return engine.run()

    result = run_once()
    assert result.incident_universe
    assert result.final_plan
    assert validate_plan(
        result.final_plan,
        scenario,
        cost,
        incidents=result.incident_universe,
    ) == []

    first = write_plan(result.final_plan, tmp_path / "a")
    second_result = run_once()
    second = write_plan(second_result.final_plan, tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
