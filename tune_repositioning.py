"""Validation-only sweep for repositioning policy thresholds.

Every candidate runs on whole *validation* days; the evaluation split is
never touched here.  Results are written as JSON and Markdown so the chosen
configuration is auditable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import evaluate

DEFAULT_CONFIGS: tuple[dict[str, object], ...] = (
    {"name": "baseline", "reposition": False},
    {
        "name": "default",
        "move_cooldown": 900.0,
        "min_expected": 0.4,
        "min_gain": 0.25,
        "min_total_expected": 1.0,
        "travel_cost_weight": 0.002,
    },
    {
        "name": "conservative",
        "move_cooldown": 1_800.0,
        "min_expected": 0.75,
        "min_gain": 0.75,
        "min_total_expected": 2.0,
        "travel_cost_weight": 0.002,
    },
    {
        "name": "utility_light",
        "move_cooldown": 1_800.0,
        "min_expected": 0.4,
        "min_gain": 0.25,
        "min_total_expected": 1.0,
        "travel_cost_weight": 0.001,
    },
    {
        "name": "utility_heavy",
        "move_cooldown": 1_800.0,
        "min_expected": 0.4,
        "min_gain": 0.25,
        "min_total_expected": 1.0,
        "travel_cost_weight": 0.004,
    },
    {
        "name": "no_inbound_cap",
        "move_cooldown": 900.0,
        "min_expected": 0.4,
        "min_gain": 0.25,
        "min_total_expected": 1.0,
        "travel_cost_weight": 0.002,
        "no_inbound_cap": True,
    },
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tune_repositioning.py",
        description="Compare repositioning thresholds on validation days.",
    )
    parser.add_argument("--days", type=int, default=24)
    parser.add_argument("--start-day", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=float, default=43_200.0)
    parser.add_argument(
        "--allocator", choices=("greedy", "csp"), default="greedy",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/demand_mlp.json"),
    )
    parser.add_argument(
        "--generator-dir", type=Path,
        default=evaluate.DEFAULT_GENERATOR_DIR,
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("experiments"),
    )
    parser.add_argument(
        "--configs", type=Path, default=None,
        help="Optional JSON list of configurations.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.days < 1:
        print("--days must be >= 1", file=sys.stderr)
        return 2
    configs = list(DEFAULT_CONFIGS)
    if args.configs is not None:
        configs = json.loads(args.configs.read_text(encoding="utf-8"))
        if not isinstance(configs, list) or not configs:
            print("--configs must contain a non-empty JSON list", file=sys.stderr)
            return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    for config in configs:
        name = str(config.get("name", f"config{len(results)}"))
        out_path = args.out_dir / f"validation_{name}.json"
        cli = [
            "--generator-dir", str(args.generator_dir),
            "--split", "validation",
            "--seed", str(args.seed),
            "--start-day", str(args.start_day),
            "--days", str(args.days),
            "--horizon", str(args.horizon),
            "--allocator", args.allocator,
            "--model", str(args.model),
            "--out", str(out_path),
            "--label", f"validation:{name}",
        ]
        if not config.get("reposition", True):
            cli.append("--no-reposition")
        for key in (
            "move_cooldown", "min_expected", "min_gain",
            "min_total_expected", "travel_cost_weight",
        ):
            if key in config:
                cli.extend([f"--{key.replace('_', '-')}", str(config[key])])
        if config.get("no_inbound_cap", False):
            cli.append("--no-inbound-cap")
        if args.verbose:
            cli.append("--verbose")
        print(f"\n=== {name} ===")
        status = evaluate.main(cli)
        if status not in (0,):
            print(f"config {name} failed with status {status}", file=sys.stderr)
            return status
        results.append(json.loads(out_path.read_text(encoding="utf-8")))

    summary = {
        "split": "validation",
        "seed": args.seed,
        "start_day": args.start_day,
        "days": args.days,
        "horizon_s": args.horizon,
        "allocator": args.allocator,
        "results": results,
    }
    summary_path = args.out_dir / "repositioning_validation.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Repositioning threshold tuning (validation days)",
        "",
        f"- Split: validation, days {args.start_day}"
        f"..{args.start_day + args.days - 1}",
        f"- Seed: {args.seed}, horizon: {args.horizon:g} s, "
        f"allocator: {args.allocator}",
        "",
        "| config | deadline % (completed) | deadline % (released) | "
        "avg response s | multi-skill % | moves | move time s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for payload in results:
        aggregate = payload["aggregate"]
        lines.append(
            f"| {payload['label'].split(':', 1)[-1]} "
            f"| {aggregate['deadline_met_completed_pct']:.1f} "
            f"| {aggregate['deadline_met_released_pct']:.1f} "
            f"| {aggregate['average_response_time_s']:.1f} "
            f"| {aggregate['multi_skill_completed_pct']:.1f} "
            f"| {aggregate['repositioning_moves']} "
            f"| {aggregate['total_move_time_s']:.0f} |"
        )
    ranked = sorted(
        results,
        key=lambda p: (
            -p["aggregate"]["deadline_met_completed_pct"],
            p["aggregate"]["average_response_time_s"],
            p["aggregate"]["total_move_time_s"],
        ),
    )
    best = ranked[0]
    lines.extend([
        "",
        f"**Best by deadline-% then response time:** "
        f"`{best['label']}` "
        f"({best['aggregate']['deadline_met_completed_pct']:.1f}% completed).",
        "",
        "All percentages aggregate raw counts over days; "
        "they are not averages of daily percentages.",
        "",
    ])
    markdown_path = args.out_dir / "repositioning_validation.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {summary_path} and {markdown_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
