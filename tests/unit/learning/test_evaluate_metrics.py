"""Tests for the evaluation aggregation helpers."""
from __future__ import annotations

import dataclasses

import pytest

from src.domain.entities import Incident, Priority
from src.planning.routing import Route
from src.planning.schedule import Assignment
from src.planning.travel_time import EdgeCostModel
from src.domain.entities import RoadStatus, TrafficState
from src.simulation.engine import IncidentOutcome, SimulationResult

import evaluate

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _cost(scenario) -> EdgeCostModel:
    return EdgeCostModel(
        graph=scenario.graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def test_day_metrics_counts_on_time_and_response(synthetic_city) -> None:
    incident = Incident(
        incident_id="I1",
        location="N1",
        priority=Priority.HIGH,
        deadline=150.0,
        required_capability="A",
        timestamp=0.0,
        time_required=10.0,
    )
    scenario = dataclasses.replace(synthetic_city, incidents=[incident])
    assignment = Assignment(
        responder_id="R0",
        incident_id="I1",
        route=Route(["N0", "N1"], 100.0, 100.0),
        start_time=0.0,
        arrival_time=100.0,
        busy_until=110.0,
    )
    result = SimulationResult(
        final_plan=[assignment],
        incident_outcomes={
            "I1": IncidentOutcome(
                incident_id="I1", status="completed",
                arrival_time=100.0, deadline_met=True,
            )
        },
        replans=[(0.0, 1)],
        incident_universe=[incident],
    )
    metrics = evaluate._day_metrics(result, scenario, _cost(scenario), 1.5)
    assert metrics["released"] == 1
    assert metrics["completed"] == 1
    assert metrics["on_time"] == 1
    assert metrics["response_time_sum_s"] == 100.0
    assert metrics["violations"] == 0
    assert metrics["runtime_s"] == 1.5


def test_aggregate_uses_raw_counts_not_mean_percentages() -> None:
    rows = [
        {
            "released": 10, "completed": 8, "in_progress": 0,
            "unhandled": 2, "on_time": 4, "response_time_sum_s": 800.0,
            "multi_skill_revealed": 4, "multi_skill_completed": 2,
            "responders_used": 3, "repositioning_moves": 1,
            "total_move_time_s": 100.0, "off_duty_assignment_starts": 0,
            "shift_completion_overruns": 0, "replans": 2,
            "violations": 0, "runtime_s": 1.0,
        },
        {
            "released": 10, "completed": 10, "in_progress": 0,
            "unhandled": 0, "on_time": 10, "response_time_sum_s": 2000.0,
            "multi_skill_revealed": 4, "multi_skill_completed": 4,
            "responders_used": 5, "repositioning_moves": 3,
            "total_move_time_s": 300.0, "off_duty_assignment_starts": 1,
            "shift_completion_overruns": 1, "replans": 4,
            "violations": 0, "runtime_s": 3.0,
        },
    ]
    aggregate = evaluate._aggregate(rows)
    assert aggregate["released"] == 20
    assert aggregate["completed"] == 18
    assert aggregate["on_time"] == 14
    assert aggregate["deadline_met_completed_pct"] == pytest.approx(
        14 / 18 * 100.0
    )
    assert aggregate["deadline_met_released_pct"] == 70.0
    assert aggregate["average_response_time_s"] == (800.0 + 2000.0) / 18
    assert aggregate["multi_skill_completed_pct"] == 75.0
    assert aggregate["mean_responders_used"] == 4.0
    assert aggregate["mean_runtime_s"] == 2.0
