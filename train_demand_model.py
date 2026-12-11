"""Train the A2 demand-forecasting MLP on historical training days.

Example
-------
    python train_demand_model.py \
        --training-days 96 --validation-days 24 \
        --sample-step 1800 --epochs 15 --hidden 24 \
        --output models/demand_mlp.json

Only training days update the weights.  Validation days are used for early
stopping (model selection) and are never part of the evaluation split.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

from src.io.loader import build_scenario
from src.learning.dataset import (
    DEFAULT_GENERATOR_DIR,
    DEFAULT_SAMPLE_STEP_S,
    DEFAULT_TARGET_WINDOW_S,
    build_examples,
)
from src.learning.features import build_schema
from src.learning.geography import build_geography
from src.learning.mlp import MLPConfig
from src.learning.model import (
    DemandModel,
    baseline_metrics,
    format_metric,
)

logger = logging.getLogger("train_demand_model")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_demand_model.py",
        description=(
            "Train the standard-library MLP that forecasts next-window "
            "incident demand per district and skill."
        ),
    )
    parser.add_argument(
        "--generator-dir", type=Path, default=DEFAULT_GENERATOR_DIR,
        help=f"Starter generator directory (default: {DEFAULT_GENERATOR_DIR}).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Generator master seed used for every split (default: 42).",
    )
    parser.add_argument(
        "--training-days", type=int, default=96,
        help="Number of whole training days (default: 96).",
    )
    parser.add_argument(
        "--validation-days", type=int, default=24,
        help="Number of whole validation days (default: 24).",
    )
    parser.add_argument(
        "--sample-step", type=float, default=DEFAULT_SAMPLE_STEP_S,
        help=(
            "Seconds between training examples within a day "
            f"(default: {DEFAULT_SAMPLE_STEP_S:g})."
        ),
    )
    parser.add_argument(
        "--target-window", type=float, default=DEFAULT_TARGET_WINDOW_S,
        help=(
            "Forecast horizon in seconds "
            f"(default: {DEFAULT_TARGET_WINDOW_S:g})."
        ),
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="SGD epochs (default: 100).",
    )
    parser.add_argument(
        "--hidden", type=int, nargs="+", default=[32],
        help="Hidden layer sizes (default: 32).",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.006,
        help="SGD learning rate (default: 0.006).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Minibatch size (default: 32).",
    )
    parser.add_argument(
        "--l2", type=float, default=1e-4,
        help="L2 regularisation strength (default: 1e-4).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("models/demand_mlp.json"),
        help="Where to write the self-contained model artifact.",
    )
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="Optional training-manifest path (default: next to --output).",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Do not print per-epoch progress.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    try:
        return _train(args)
    except (ValueError, FileNotFoundError) as exc:
        logger.error("training error: %s", exc)
        return 2
    except Exception:  # noqa: BLE001 — last resort
        logger.exception("unexpected training error")
        return 3


def _train(args: argparse.Namespace) -> int:
    for name in (
        "training_days", "validation_days", "epochs", "batch_size",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 0")
    if args.training_days == 0:
        raise ValueError("--training-days must be at least 1")
    if not math.isfinite(args.sample_step) or args.sample_step <= 0:
        raise ValueError("--sample-step must be finite and positive")
    if not math.isfinite(args.target_window) or args.target_window <= 0:
        raise ValueError("--target-window must be finite and positive")

    city_dir = args.generator_dir / "city"
    scenario = build_scenario(city_dir, require_incidents=False)
    geography = build_geography(scenario.nodes)
    schema = build_schema(scenario, geography)
    logger.info(
        "city: %d nodes, %d responders, %d skills; %d features -> %d outputs",
        scenario.graph.nodes_count(), len(scenario.responders),
        len(schema.skills), schema.size, schema.output_size,
    )

    logger.info("building %d training days", args.training_days)
    train_examples = build_examples(
        range(args.training_days), "training", scenario, schema, geography,
        seed=args.seed, generator_dir=args.generator_dir,
        step=args.sample_step, target_window=args.target_window,
    )
    logger.info("building %d validation days", args.validation_days)
    validation_examples = build_examples(
        range(args.validation_days), "validation", scenario, schema, geography,
        seed=args.seed, generator_dir=args.generator_dir,
        step=args.sample_step, target_window=args.target_window,
    )
    logger.info(
        "examples: %d train, %d validation",
        len(train_examples), len(validation_examples),
    )

    config = MLPConfig(
        hidden_layers=tuple(args.hidden),
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        l2=args.l2,
        seed=args.seed,
    )
    metadata = {
        "generator_seed": args.seed,
        "training_days": args.training_days,
        "validation_days": args.validation_days,
        "sample_step_s": args.sample_step,
        "target_window_s": args.target_window,
        "generator_dir": str(args.generator_dir),
        "notes": (
            "Trained only on training days; validation days select the best "
            "epoch. Evaluation days are never used here."
        ),
    }
    model = DemandModel.fit(
        train_examples, schema, config,
        validation_examples=validation_examples,
        metadata=metadata,
        progress=not args.quiet,
    )
    baselines = baseline_metrics(validation_examples, schema)
    model.metadata.update({
        "validation_mean_baseline_mse": baselines["mean_mse"],
        "validation_persistence_mse": baselines["persistence_mse"],
    })

    output = args.output
    model.save(output)
    manifest_path = args.manifest or output.with_name(
        output.stem + "_training.json"
    )
    manifest = {
        "model": str(output),
        "config": config.to_dict(),
        "metadata": model.metadata,
        "feature_names": list(schema.feature_names),
        "output_labels": [
            {"district": d, "skill": s} for d, s in schema.output_labels()
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    logger.info(
        "train MSE=%s MAE=%s | validation MSE=%s MAE=%s",
        format_metric(model.metadata["train_mse"]),
        format_metric(model.metadata["train_mae"]),
        format_metric(model.metadata["validation_mse"]),
        format_metric(model.metadata["validation_mae"]),
    )
    logger.info(
        "validation baselines: constant mean MSE=%s, persistence MSE=%s",
        format_metric(baselines["mean_mse"]),
        format_metric(baselines["persistence_mse"]),
    )
    logger.info("wrote model to %s and manifest to %s", output, manifest_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
