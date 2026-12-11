"""Frozen forecast-quality evaluation for the saved demand model.

This complements ``evaluate.py``: the policy evaluation measures dispatch
outcomes, while this script measures the MLP's next-30-minute demand forecasts
on the held-out days.  Targets are historical outcomes and are used only for
scoring; the model inputs are built exactly as at inference time.

The evaluation split is never used for training or early stopping.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from src.io.loader import build_scenario
from src.learning.dataset import (
    DEFAULT_GENERATOR_DIR,
    DemandExample,
    build_examples,
)
from src.learning.geography import build_geography
from src.learning.model import DemandModel

DEFAULT_OUT = Path("experiments/evaluation_forecast.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate_forecast.py",
        description="Score the saved MLP on held-out evaluation days.",
    )
    parser.add_argument(
        "--generator-dir", type=Path, default=DEFAULT_GENERATOR_DIR,
    )
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--start-day", type=int, default=0)
    parser.add_argument("--days", type=int, default=8)
    parser.add_argument(
        "--model", type=Path, default=Path("models/demand_mlp.json"),
    )
    parser.add_argument("--step", type=float, default=1_800.0)
    parser.add_argument("--target-window", type=float, default=1_800.0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


def _error_metrics(
    predictions: list[tuple[float, ...]],
    examples: list[DemandExample],
) -> dict[str, float]:
    if not examples:
        return {"mse": math.nan, "mae": math.nan}
    width = len(examples[0].targets)
    n = len(examples)
    mse = sum(
        sum((p - t) ** 2 for p, t in zip(prediction, example.targets))
        / width
        for prediction, example in zip(predictions, examples)
    ) / n
    mae = sum(
        sum(abs(p - t) for p, t in zip(prediction, example.targets))
        / width
        for prediction, example in zip(predictions, examples)
    ) / n
    return {"mse": mse, "mae": mae}


def _constant_predictions(
    examples: list[DemandExample],
    means: tuple[float, ...],
) -> list[tuple[float, ...]]:
    return [means for _ in examples]


def _persistence_predictions(
    examples: list[DemandExample],
    feature_names: tuple[str, ...],
    output_labels: list[tuple[int, str]],
) -> list[tuple[float, ...]] | None:
    indexes: list[int] = []
    for district, skill in output_labels:
        try:
            indexes.append(feature_names.index(
                f"demand_1800_{district}_{skill}"
            ))
        except ValueError:
            return None
    return [
        tuple(example.features[index] for index in indexes)
        for example in examples
    ]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.days < 1:
            raise ValueError("--days must be >= 1")
        model = DemandModel.load(args.model)
        scenario = build_scenario(
            args.generator_dir / "city", require_incidents=False
        )
        geography = build_geography(scenario.nodes)
        if not model.compatible_with(scenario, geography):
            raise ValueError("model schema does not match the city roster")

        per_day: list[dict[str, object]] = []
        all_examples: list[DemandExample] = []
        for offset in range(args.days):
            day = args.start_day + offset
            examples = build_examples(
                [day], args.split, scenario, model.schema, geography,
                seed=args.seed,
                generator_dir=args.generator_dir,
                step=args.step,
                target_window=args.target_window,
            )
            all_examples.extend(examples)
            predictions = [
                model.predict(example.features) for example in examples
            ]
            metrics = _error_metrics(predictions, examples)
            metrics["day"] = day
            metrics["examples"] = len(examples)
            per_day.append(metrics)
            print(
                f"day {day:02d} | examples={len(examples):3d} "
                f"MSE={metrics['mse']:.4f} MAE={metrics['mae']:.4f}"
            )

        predictions = [
            model.predict(example.features) for example in all_examples
        ]
        model_metrics = _error_metrics(predictions, all_examples)
        constant = _constant_predictions(
            all_examples, model.target_scaler.mean
        )
        constant_metrics = _error_metrics(constant, all_examples)
        output_labels = list(model.schema.output_labels())
        persistence = _persistence_predictions(
            all_examples, model.schema.feature_names, output_labels
        )
        persistence_metrics = (
            _error_metrics(persistence, all_examples)
            if persistence is not None else {"mse": math.nan, "mae": math.nan}
        )

        payload = {
            "config": {
                "split": args.split,
                "seed": args.seed,
                "start_day": args.start_day,
                "days": args.days,
                "step_s": args.step,
                "target_window_s": args.target_window,
                "model": str(args.model),
            },
            "aggregate": {
                "examples": len(all_examples),
                "model": model_metrics,
                "constant_train_mean": constant_metrics,
                "persistence": persistence_metrics,
            },
            "days": per_day,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"\n{args.split}: {len(all_examples)} examples | "
            f"model MSE={model_metrics['mse']:.4f} "
            f"MAE={model_metrics['mae']:.4f} | "
            f"constant MSE={constant_metrics['mse']:.4f} | "
            f"persistence MSE={persistence_metrics['mse']:.4f}"
        )
        print(f"wrote {args.out}")
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"forecast evaluation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
