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
from src.io.writer import write_plan, write_statistics, write_timeline
from src.planning.allocation import (
    ConstraintAllocator,
    GreedyAllocator,
)
from src.planning.routing import AStarRouter
from src.planning.travel_time import build_edge_cost_model
from src.simulation.engine import SimulationConfig, SimulationEngine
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
        "--horizon", type=float, default=float("inf"),
        help=(
            "Simulation horizon in seconds (default: simulate fully). "
            "Events after the horizon are ignored."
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
    scenario = build_scenario(args.scenario)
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
    engine = SimulationEngine(
        scenario, allocator, cost, router,
        cfg=SimulationConfig(horizon=args.horizon),
    )
    result = engine.run()
    logger.info(
        "plan produced: %d assignments, %d replans, allocator=%s",
        len(result.final_plan), len(result.replans), args.allocator,
    )

    hard = validate_plan(result.final_plan, scenario, cost)
    soft = deadline_violations(result.final_plan, scenario)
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
    stats_path = write_statistics(result, scenario, args.out)
    timeline_path = write_timeline(result.timeline, args.out)
    logger.info("wrote %s, %s, and %s", plan_path, stats_path, timeline_path)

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