"""Unit tests for src.config (Stage 1).

The config module is simple data, but its invariants matter: several later
stages assume (a) every priority has a weight, (b) every traffic state has a
multiplier, (c) multipliers are >= 1 and monotone, (d) the blocked threshold
is a probability.
"""
from __future__ import annotations

import pytest

from src.config import (
    BLOCKED_RISK_THRESHOLD,
    CONGESTION_MULTIPLIER,
    LATE_ARRIVAL_PENALTY,
    MIN_REPLAN_INTERVAL_S,
    PRIORITY_WEIGHTS,
    TRAFFIC_MULTIPLIER,
)
from src.domain.entities import Priority, TrafficState


def test_priority_weights_are_ordered():
    assert PRIORITY_WEIGHTS[Priority.CRITICAL] > PRIORITY_WEIGHTS[Priority.HIGH]
    assert PRIORITY_WEIGHTS[Priority.HIGH] > PRIORITY_WEIGHTS[Priority.MEDIUM]
    assert PRIORITY_WEIGHTS[Priority.MEDIUM] > PRIORITY_WEIGHTS[Priority.LOW]
    assert PRIORITY_WEIGHTS[Priority.LOW] > 0


def test_priority_weights_cover_all_priorities():
    assert set(PRIORITY_WEIGHTS) == set(Priority)


def test_traffic_multipliers_cover_all_states():
    assert set(TRAFFIC_MULTIPLIER) == set(TrafficState)


def test_traffic_multipliers_monotone():
    assert TRAFFIC_MULTIPLIER[TrafficState.LOW] > 0
    assert (
        TRAFFIC_MULTIPLIER[TrafficState.LOW]
        <= TRAFFIC_MULTIPLIER[TrafficState.MEDIUM]
        <= TRAFFIC_MULTIPLIER[TrafficState.HIGH]
    )


def test_congestion_multiplier_is_above_one():
    assert CONGESTION_MULTIPLIER >= 1.0


def test_blocked_threshold_is_probability():
    assert 0.0 < BLOCKED_RISK_THRESHOLD < 1.0


def test_late_arrival_penalty_positive():
    assert LATE_ARRIVAL_PENALTY > 0


def test_min_replan_interval_nonnegative():
    assert MIN_REPLAN_INTERVAL_S >= 0


@pytest.mark.parametrize(
    "value", [CONGESTION_MULTIPLIER, LATE_ARRIVAL_PENALTY, MIN_REPLAN_INTERVAL_S]
)
def test_numeric_constants_are_finite(value):
    import math

    assert math.isfinite(value)