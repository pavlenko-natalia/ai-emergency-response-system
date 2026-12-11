"""Frozen multi-day evaluation for the A2 repositioning component.

Runs whole generated days from one split, with or without the learned
repositioning policy, and writes per-day and aggregate metrics as JSON.

The evaluation split is never used to tune thresholds or model weights:
tuning happens on validation days (see ``tune_repositioning.py``).
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

from src.config import TIME_EPSILON
from src.domain.scenario import Scenario
from src.io.loader import build_scenario
from src.learning.geography import Geography, build_geography
from src.learning.model import DEFAULT_MODEL_PATH, DemandModel
from src.learning.policy import (
    DEFAULT_MAX_MOVE_DURATION_S,
    DEFAULT_MIN_EXPECTED,
    DEFAULT_MIN_GAIN,
    DEFAULT_MIN_TOTAL_EXPECTED,
    DEFAULT_MOVE_COOLDOWN_S,
    DEFAULT_POLICY_TICK_S,
    ForecastPolicyConfig,
    ForecastRepositioningPolicy,
)
from src.planning.allocation import (
    ConstraintAllocator,
    GreedyAllocator,
)
from src.planning.routing import AStarRouter
from src.planning.travel_time import build_edge_cost_model
from src.simulation.engine import SimulationConfig, SimulationEngine
from src.simulation.feed import GeneratorIncidentFeed
from src.validation.plan_validator import validate_plan

logger = logging.getLogger("evaluate")

DEFAULT_GENERATOR_DIR = (
    Path(__file__).resolve().parent / "Assignment_2_Emergency_Response"
)
DEFAULT_HORIZON_S = 43_200.0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description="Run whole generator days and aggregate A2 metrics.",
    )
    parser.add_argument(
        "--generator-dir", type=Path, default=DEFAULT_GENERATOR_DIR,
    )
    parser.add_argument(
        "--split", choices=("training", "validation", "evaluation"),
        default="evaluation",
        help="Generator split (default: evaluation).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-day", type=int, default=0)
    parser.add_argument("--days", type=int, default=8)
    parser.add_argument(
        "--horizon", type=float, default=DEFAULT_HORIZON_S,
        help=f"Simulation horizon per day (default: {DEFAULT_HORIZON_S:g} s).",
    )
    parser.add_argument(
        "--allocator", choices=("greedy", "csp"), default="greedy",
        help="Allocation strategy (default: greedy for multi-day speed).",
    )
    parser.add_argument(
        "--no-reposition", action="store_true",
        help="Disable the learned repositioning policy (baseline arm).",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        "--policy-tick", type=float, default=DEFAULT_POLICY_TICK_S,
    )
    parser.add_argument(
        "--max-move-duration", type=float, default=DEFAULT_MAX_MOVE_DURATION_S,
    )
    parser.add_argument(
        "--move-cooldown", type=float, default=DEFAULT_MOVE_COOLDOWN_S,
    )
    parser.add_argument(
        "--min-expected", type=float, default=DEFAULT_MIN_EXPECTED,
    )
    parser.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    parser.add_argument(
        "--min-total-expected", type=float,
        default=DEFAULT_MIN_TOTAL_EXPECTED,
    )
    parser.add_argument(
        "--travel-cost-weight", type=float, default=0.002,
        help="Utility penalty per second of travel (default: 0.002).",
    )
    parser.add_argument(
        "--no-inbound-cap", action="store_true",
        help="Allow unlimited responders to converge on one district.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser


def _make_allocator(name: str, scenario: Scenario, cost, router):
    if name == "csp":
        return ConstraintAllocator(scenario, cost, router)
    return GreedyAllocator(scenario, cost, router)


def _build_policy(
    args: argparse.Namespace,
    model: DemandModel | None,
    geography: Geography | None,
):
    if args.no_reposition:
        return None
    assert model is not None and geography is not None
    return ForecastRepositioningPolicy(
        model, geography,
        ForecastPolicyConfig(
            max_move_duration_s=args.max_move_duration,
            move_cooldown_s=args.move_cooldown,
            min_expected=args.min_expected,
            min_gain=args.min_gain,
            min_total_expected=args.min_total_expected,
            travel_cost_weight=args.travel_cost_weight,
            inbound_cap=not args.no_inbound_cap,
        ),
    )


def _day_metrics(result, scenario, cost, runtime) -> dict[str, object]:
    incidents = result.incident_universe
    by_id = {incident.incident_id: incident for incident in incidents}
    assignments = {a.incident_id: a for a in result.final_plan}
    completed = [
        iid for iid, outcome in result.incident_outcomes.items()
        if outcome.status == "completed"
    ]
    in_progress = [
        iid for iid, outcome in result.incident_outcomes.items()
        if outcome.status == "in_progress"
    ]
    unhandled = [
        iid for iid, outcome in result.incident_outcomes.items()
        if outcome.status == "unhandled"
    ]
    on_time = 0
    response_times: list[float] = []
    for iid in completed:
        incident = by_id[iid]
        assignment = assignments[iid]
        response_times.append(assignment.arrival_time - incident.timestamp)
        if assignment.arrival_time <= incident.deadline + TIME_EPSILON:
            on_time += 1

    multi_ids = {
        incident.incident_id for incident in incidents
        if len(incident.required_capabilities) > 1
    }
    responders_by_id = {r.responder_id: r for r in scenario.responders}
    off_duty = 0
    overruns = 0
    for assignment in result.final_plan:
        responder = responders_by_id.get(assignment.responder_id)
        if responder is None or not responder.shift_intervals:
            continue
        if not responder.is_on_duty(assignment.start_time):
            off_duty += 1
            continue
        interval = next(
            s for s in responder.shift_intervals
            if s.contains(assignment.start_time)
        )
        if assignment.busy_until > interval.end + TIME_EPSILON:
            overruns += 1

    violations = validate_plan(
        result.final_plan, scenario, cost,
        incidents=incidents,
        repositionings=result.repositionings,
    )
    move_times = [
        move.arrival_time - move.start_time
        for move in result.repositionings
    ]
    return {
        "released": len(incidents),
        "completed": len(completed),
        "in_progress": len(in_progress),
        "unhandled": len(unhandled),
        "on_time": on_time,
        "response_time_sum_s": sum(response_times),
        "multi_skill_revealed": sum(
            1 for incident in incidents
            if incident.incident_id in multi_ids
        ),
        "multi_skill_completed": sum(
            1 for iid in completed if iid in multi_ids
        ),
        "responders_used": len({
            a.responder_id for a in result.final_plan
        }),
        "repositioning_moves": len(result.repositionings),
        "responders_repositioned": len({
            move.responder_id for move in result.repositionings
        }),
        "total_move_time_s": sum(move_times),
        "average_move_time_s": (
            sum(move_times) / len(move_times) if move_times else 0.0
        ),
        "off_duty_assignment_starts": off_duty,
        "shift_completion_overruns": overruns,
        "replans": len(result.replans),
        "violations": len(violations),
        "violation_kinds": sorted({v.kind for v in violations}),
        "runtime_s": runtime,
    }


def _aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    sum_fields = (
        "released", "completed", "in_progress", "unhandled", "on_time",
        "response_time_sum_s", "multi_skill_revealed",
        "multi_skill_completed", "repositioning_moves",
        "total_move_time_s", "off_duty_assignment_starts",
        "shift_completion_overruns", "replans", "violations",
    )
    totals = {
        field: sum(int(row[field]) for row in rows)  # type: ignore[arg-type]
        for field in sum_fields
    }
    responders = [int(row["responders_used"]) for row in rows]
    runtimes = [float(row["runtime_s"]) for row in rows]
    completed = totals["completed"]
    released = totals["released"]
    return {
        "days": len(rows),
        **totals,
        "deadline_met_completed_pct": (
            100.0 * totals["on_time"] / completed if completed else 0.0
        ),
        "deadline_met_released_pct": (
            100.0 * totals["on_time"] / released if released else 0.0
        ),
        "average_response_time_s": (
            totals["response_time_sum_s"] / completed if completed else 0.0
        ),
        "multi_skill_completed_pct": (
            100.0 * totals["multi_skill_completed"]
            / totals["multi_skill_revealed"]
            if totals["multi_skill_revealed"] else 0.0
        ),
        "mean_responders_used": statistics.fmean(responders),
        "mean_runtime_s": statistics.fmean(runtimes),
    }


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    try:
        return _run(args)
    except (ValueError, FileNotFoundError) as exc:
        logger.error("evaluation error: %s", exc)
        return 2
    except Exception:  # noqa: BLE001
        logger.exception("unexpected evaluation error")
        return 3


def _run(args: argparse.Namespace) -> int:
    if args.days < 1:
        raise ValueError("--days must be >= 1")
    if not 0 <= args.start_day:
        raise ValueError("--start-day must be >= 0")
    city_dir = args.generator_dir / "city"
    scenario = build_scenario(city_dir, require_incidents=False)
    cost = build_edge_cost_model(scenario)
    router = AStarRouter(scenario.graph)

    model: DemandModel | None = None
    geography: Geography | None = None
    if not args.no_reposition:
        model = DemandModel.load(args.model)
        geography = build_geography(scenario.nodes)
        if not model.compatible_with(scenario, geography):
            raise ValueError("model schema does not match the city roster")
        policy_config = ForecastPolicyConfig(
            max_move_duration_s=args.max_move_duration,
            move_cooldown_s=args.move_cooldown,
            min_expected=args.min_expected,
            min_gain=args.min_gain,
            min_total_expected=args.min_total_expected,
            travel_cost_weight=args.travel_cost_weight,
            inbound_cap=not args.no_inbound_cap,
        )
        logger.warning("policy config: %s", policy_config.to_dict())

    rows: list[dict[str, object]] = []
    for offset in range(args.days):
        day = args.start_day + offset
        feed = GeneratorIncidentFeed(
            seed=args.seed,
            day=day,
            split=args.split,
            horizon=args.horizon,
            generator_dir=args.generator_dir,
        )
        allocator = _make_allocator(
            args.allocator, scenario, cost, router
        )
        policy = _build_policy(args, model, geography)
        engine = SimulationEngine(
            scenario, allocator, cost, router,
            cfg=SimulationConfig(
                horizon=args.horizon,
                policy_tick=args.policy_tick,
                max_move_duration_s=args.max_move_duration,
            ),
            feed=feed,
            repositioner=policy,
        )
        started = time.perf_counter()
        result = engine.run()
        runtime = time.perf_counter() - started
        metrics = _day_metrics(result, scenario, cost, runtime)
        metrics["day"] = day
        metrics["split"] = args.split
        rows.append(metrics)
        print(
            f"day {day:02d} | released={metrics['released']:3d} "
            f"completed={metrics['completed']:3d} "
            f"on_time={metrics['on_time']:3d} "
            f"moves={metrics['repositioning_moves']:3d} "
            f"runtime={runtime:6.1f}s "
            f"violations={metrics['violations']}"
        )

    aggregate = _aggregate(rows)
    payload = {
        "label": args.label or (
            f"{args.split}:{args.start_day}+{args.days}:"
            f"{args.allocator}:"
            f"{'baseline' if args.no_reposition else 'reposition'}"
        ),
        "config": {
            "split": args.split,
            "seed": args.seed,
            "start_day": args.start_day,
            "days": args.days,
            "horizon_s": args.horizon,
            "allocator": args.allocator,
            "repositioning": not args.no_reposition,
            "model": str(args.model) if not args.no_reposition else None,
            "policy": None if args.no_reposition else {
                "policy_tick_s": args.policy_tick,
                "max_move_duration_s": args.max_move_duration,
                "move_cooldown_s": args.move_cooldown,
                "min_expected": args.min_expected,
                "min_gain": args.min_gain,
                "min_total_expected": args.min_total_expected,
                "travel_cost_weight": args.travel_cost_weight,
                "inbound_cap": not args.no_inbound_cap,
            },
        },
        "aggregate": aggregate,
        "days": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n{payload['label']}\n"
        f"  released={aggregate['released']} "
        f"completed={aggregate['completed']} "
        f"on_time={aggregate['on_time']} "
        f"({aggregate['deadline_met_completed_pct']:.1f}% completed, "
        f"{aggregate['deadline_met_released_pct']:.1f}% released)\n"
        f"  avg response={aggregate['average_response_time_s']:.1f}s "
        f"multi-skill={aggregate['multi_skill_completed_pct']:.1f}% "
        f"moves={aggregate['repositioning_moves']} "
        f"move time={aggregate['total_move_time_s']:.0f}s\n"
        f"  violations={aggregate['violations']} "
        f"mean runtime={aggregate['mean_runtime_s']:.1f}s/day"
    )
    print(f"wrote {args.out}")
    if aggregate["violations"]:
        logger.error("evaluation produced hard-constraint violations")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
