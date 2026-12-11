"""Entry point for the emergency-response decision-support system.

Usage
-----
    python run.py --scenario <dir> --out <dir> [--allocator {csp,greedy}]
                  [--horizon <seconds>] [--verbose]

Outputs
-------
``<out>/plan.json`` and ``<out>/statistics.txt``. Both are written even when
the plan contains hard-constraint violations, so the reviewer can inspect
exactly what went wrong.

Exit codes
----------
* ``0`` — success; plan is valid (no hard violations).
* ``1`` — plan has hard violations; both files are still written.
* ``2`` — data error (missing file, malformed schema, referential problem).
* ``3`` — unexpected exception (allocator / engine / writer bug).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.io.loader import DataError, build_scenario
from src.io.writer import (
    write_plan,
    write_repositionings,
    write_statistics,
    write_timeline,
)
from src.learning.geography import build_geography
from src.learning.model import DEFAULT_MODEL_PATH, DemandModel
from src.learning.policy import (
    DEFAULT_MAX_MOVE_DURATION_S,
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
from src.simulation.feed import (
    DEFAULT_GENERATOR_HORIZON_S,
    DEFAULT_POLL_INTERVAL_S,
    GeneratorIncidentFeed,
)
from src.validation.plan_validator import deadline_violations, validate_plan

logger = logging.getLogger("run")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description=(
            "Emergency-response decision support for post-storm dispatch. "
            "Produces plan.json and statistics.txt."
        ),
    )
    p.add_argument(
        "--scenario", required=True, type=Path,
        help="Scenario directory (containing city_graph.json, responders.csv, …).",
    )
    p.add_argument(
        "--out", required=True, type=Path,
        help="Output directory for plan.json and statistics.txt.",
    )
    p.add_argument(
        "--allocator", choices=("csp", "greedy"), default="csp",
        help="Allocation strategy (default: csp).",
    )
    p.add_argument(
        "--horizon", type=float, default=None,
        help=(
            "Simulation horizon in seconds. Default: simulate fully for "
            "static scenarios, 43200 s for generator mode."
        ),
    )
    p.add_argument(
        "--feed", choices=("static", "generator"), default="static",
        help=(
            "Incident source. static replays incidents.csv at its recorded "
            "timestamps; generator polls the A2 starter generator online."
        ),
    )
    p.add_argument(
        "--generator-dir", type=Path, default=None,
        help=(
            "Directory containing incident_generator.py and demand_process.py. "
            "Defaults to the parent of --scenario in generator mode."
        ),
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Generator master seed (generator mode only; default: 42).",
    )
    p.add_argument(
        "--day", type=int, default=0,
        help="Generator day index (generator mode only; default: 0).",
    )
    p.add_argument(
        "--split", choices=("training", "validation", "evaluation"),
        default="training",
        help="Generator split (generator mode only; default: training).",
    )
    p.add_argument(
        "--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S,
        help=(
            "Generator polling interval in seconds "
            f"(default: {DEFAULT_POLL_INTERVAL_S:g})."
        ),
    )
    p.add_argument(
        "--reposition", action="store_true",
        help=(
            "Enable learning-driven idle repositioning (generator mode only). "
            "Needs a trained model; moves are written to repositioning.json."
        ),
    )
    p.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL_PATH,
        help=(
            "Trained demand-model artifact for --reposition "
            f"(default: {DEFAULT_MODEL_PATH})."
        ),
    )
    p.add_argument(
        "--policy-tick", type=float, default=DEFAULT_POLICY_TICK_S,
        help=(
            "Seconds between repositioning-policy ticks "
            f"(default: {DEFAULT_POLICY_TICK_S:g})."
        ),
    )
    p.add_argument(
        "--max-move-duration", type=float, default=DEFAULT_MAX_MOVE_DURATION_S,
        help=(
            "Longest acceptable idle move in seconds "
            f"(default: {DEFAULT_MAX_MOVE_DURATION_S:g})."
        ),
    )
    p.add_argument(
        "--move-cooldown", type=float, default=DEFAULT_MOVE_COOLDOWN_S,
        help=(
            "Minimum seconds between moves for one responder "
            f"(default: {DEFAULT_MOVE_COOLDOWN_S:g})."
        ),
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG logging.",
    )
    return p


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def _make_allocator(name: str, scenario, cost, router):
    if name == "csp":
        return ConstraintAllocator(scenario, cost, router)
    if name == "greedy":
        return GreedyAllocator(scenario, cost, router)
    raise ValueError(f"unknown allocator {name!r}")


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    _configure_logging(args.verbose)

    try:
        return _run(args)
    except DataError as exc:
        logger.error("data error: %s", exc)
        return 2
    except Exception:  # noqa: BLE001 — last resort, log + exit 3
        logger.exception("unexpected error")
        return 3


def _run(args: argparse.Namespace) -> int:
    generator_mode = args.feed == "generator"
    scenario = build_scenario(
        args.scenario, require_incidents=not generator_mode
    )
    logger.info(
        "scenario loaded: %d nodes, %d roads, %d responders, %d incidents",
        scenario.graph.nodes_count(),
        scenario.graph.edges_count(),
        len(scenario.responders),
        len(scenario.incidents),
    )

    cost = build_edge_cost_model(scenario)
    router = AStarRouter(scenario.graph)
    allocator = _make_allocator(args.allocator, scenario, cost, router)

    horizon = args.horizon
    if horizon is None:
        horizon = DEFAULT_GENERATOR_HORIZON_S if generator_mode else float("inf")

    feed = None
    if generator_mode:
        generator_dir = args.generator_dir or args.scenario.parent
        feed = GeneratorIncidentFeed(
            seed=args.seed,
            day=args.day,
            split=args.split,
            poll_interval=args.poll_interval,
            horizon=horizon,
            generator_dir=generator_dir,
        )
        logger.info(
            "generator feed: seed=%d split=%s day=%d poll=%.0fs horizon=%.0fs",
            args.seed, args.split, args.day, args.poll_interval, horizon,
        )

    repositioner = None
    if args.reposition:
        if not generator_mode:
            raise DataError(
                "--reposition is supported in generator mode only "
                "(static A1 scenarios have no public district grid)"
            )
        geography = build_geography(scenario.nodes)
        try:
            model = DemandModel.load(args.model)
        except (FileNotFoundError, ValueError) as exc:
            raise DataError(
                f"cannot load demand model {args.model}: {exc}"
            ) from exc
        if not model.compatible_with(scenario, geography):
            raise DataError(
                f"demand model {args.model} was trained on a different "
                "city or roster"
            )
        repositioner = ForecastRepositioningPolicy(
            model, geography,
            ForecastPolicyConfig(
                max_move_duration_s=args.max_move_duration,
                move_cooldown_s=args.move_cooldown,
            ),
        )
        logger.info(
            "repositioning enabled: model=%s tick=%.0fs max_move=%.0fs "
            "cooldown=%.0fs",
            args.model, args.policy_tick, args.max_move_duration,
            args.move_cooldown,
        )

    engine = SimulationEngine(
        scenario, allocator, cost, router,
        cfg=SimulationConfig(
            horizon=horizon,
            policy_tick=args.policy_tick,
            max_move_duration_s=args.max_move_duration,
        ),
        feed=feed,
        repositioner=repositioner,
    )
    result = engine.run()
    logger.info(
        "plan produced: %d assignments, %d moves, %d replans, "
        "%d incidents released, allocator=%s",
        len(result.final_plan), len(result.repositionings),
        len(result.replans), len(result.incident_universe), args.allocator,
    )

    hard = validate_plan(
        result.final_plan, scenario, cost,
        incidents=result.incident_universe,
        repositionings=result.repositionings,
    )
    soft = deadline_violations(
        result.final_plan, scenario, incidents=result.incident_universe
    )
    for v in hard:
        logger.warning(
            "HARD  [%s] assignment#%d: %s",
            v.kind, v.assignment_idx, v.detail,
        )
    for v in soft:
        logger.info(
            "soft  [%s] assignment#%d: %s",
            v.kind, v.assignment_idx, v.detail,
        )

    plan_path = write_plan(result.final_plan, args.out)
    stats_path = write_statistics(
        result, scenario, args.out, incidents=result.incident_universe
    )
    timeline_path = write_timeline(result.timeline, args.out)
    moves_path = write_repositionings(result.repositionings, args.out)
    logger.info(
        "wrote %s, %s, %s, and %s",
        plan_path, stats_path, timeline_path, moves_path,
    )

    if hard:
        logger.error(
            "plan contains %d hard-constraint violations; "
            "files written to %s for inspection",
            len(hard), args.out,
        )
        return 1

    logger.info("plan is valid")
    return 0


if __name__ == "__main__":  # pragma: no cover — exercised via main()
    sys.exit(main())