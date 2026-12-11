"""Tests for the frozen forecast-evaluation helpers."""
from __future__ import annotations

import math

import pytest

from src.learning.dataset import DemandExample

import evaluate_forecast


def test_error_metrics_perfect_predictions() -> None:
    examples = [
        DemandExample(now=0.0, features=(), targets=(1.0, 2.0)),
        DemandExample(now=1800.0, features=(), targets=(3.0, 4.0)),
    ]
    predictions = [example.targets for example in examples]
    metrics = evaluate_forecast._error_metrics(predictions, examples)
    assert metrics["mse"] == 0.0
    assert metrics["mae"] == 0.0


def test_error_metrics_average_over_outputs_and_examples() -> None:
    examples = [
        DemandExample(now=0.0, features=(), targets=(1.0, 3.0)),
        DemandExample(now=1800.0, features=(), targets=(5.0, 7.0)),
    ]
    predictions = [(2.0, 1.0), (4.0, 9.0)]
    # Per-example MSE: (1 + 4) / 2 = 2.5 and (1 + 4) / 2 = 2.5.
    metrics = evaluate_forecast._error_metrics(predictions, examples)
    assert metrics["mse"] == pytest.approx(2.5)
    assert metrics["mae"] == pytest.approx(1.5)


def test_error_metrics_empty_is_nan() -> None:
    metrics = evaluate_forecast._error_metrics([], [])
    assert math.isnan(metrics["mse"])
    assert math.isnan(metrics["mae"])


def test_persistence_predictions_use_previous_window_features() -> None:
    examples = [
        DemandExample(now=0.0, features=(7.0, 8.0, 9.0), targets=(0.0, 0.0)),
    ]
    predictions = evaluate_forecast._persistence_predictions(
        examples,
        ("demand_1800_0_A", "demand_1800_1_A"),
        [(0, "A"), (1, "A")],
    )
    assert predictions == [(7.0, 8.0)]


def test_persistence_predictions_missing_feature_returns_none() -> None:
    examples = [
        DemandExample(now=0.0, features=(7.0,), targets=(0.0,)),
    ]
    assert evaluate_forecast._persistence_predictions(
        examples, ("other",), [(0, "A")]
    ) is None
