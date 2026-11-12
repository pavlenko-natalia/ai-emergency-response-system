"""Unit tests for src.planning.travel_time (Stage 6)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.config import (
    BLOCKED_RISK_THRESHOLD,
    CONGESTION_MULTIPLIER,
    TRAFFIC_MULTIPLIER,
)
from src.domain.entities import Node, Road, RoadStatus, TrafficState
from src.domain.graph import Graph
from src.io.loader import build_scenario
from src.planning.travel_time import (
    CostConfig,
    EdgeCostModel,
    build_edge_cost_model,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _one_hot_status(s: RoadStatus) -> dict[RoadStatus, float]:
    return {x: (1.0 if x == s else 0.0) for x in RoadStatus}


def _one_hot_traffic(t: TrafficState) -> dict[TrafficState, float]:
    return {x: (1.0 if x == t else 0.0) for x in TrafficState}


def _two_node_graph(
    distance: float = 150.0, speed: float = 30.0
) -> Graph:
    a = Node(id="A", name="A", x=0.0, y=0.0, type="normal")
    b = Node(id="B", name="B", x=1.0, y=1.0, type="normal")
    road = Road(src="A", dst="B", distance=distance, speed=speed, road_type="main")
    return Graph([a, b], [road])


_OPEN_LOW_FALLBACK = _one_hot_status(RoadStatus.OPEN)
_LOW_TRAFFIC_FALLBACK = _one_hot_traffic(TrafficState.LOW)


def _model(
    *,
    status_beliefs: dict | None = None,
    traffic_beliefs: dict | None = None,
    status_fallback: dict | None = None,
    traffic_fallback: dict | None = None,
    config: CostConfig | None = None,
    distance: float = 150.0,
    speed: float = 30.0,
) -> EdgeCostModel:
    return EdgeCostModel(
        graph=_two_node_graph(distance=distance, speed=speed),
        status_beliefs=status_beliefs or {},
        traffic_beliefs=traffic_beliefs or {},
        status_fallback=status_fallback or _OPEN_LOW_FALLBACK,
        traffic_fallback=traffic_fallback or _LOW_TRAFFIC_FALLBACK,
        config=config,
    )


# ---------------------------------------------------------------------------
# CostConfig
# ---------------------------------------------------------------------------

def test_cost_config_defaults_from_config_module() -> None:
    cfg = CostConfig()
    assert cfg.congestion_multiplier == CONGESTION_MULTIPLIER
    assert cfg.blocked_risk_threshold == BLOCKED_RISK_THRESHOLD
    assert cfg.traffic_multiplier == TRAFFIC_MULTIPLIER


def test_cost_config_rejects_congestion_below_one() -> None:
    with pytest.raises(ValueError, match="congestion_multiplier"):
        CostConfig(congestion_multiplier=0.9)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_cost_config_rejects_invalid_blocked_threshold(bad: float) -> None:
    with pytest.raises(ValueError, match="blocked_risk_threshold"):
        CostConfig(blocked_risk_threshold=bad)


def test_cost_config_rejects_missing_traffic_state() -> None:
    with pytest.raises(ValueError, match="missing"):
        CostConfig(
            traffic_multiplier={TrafficState.LOW: 1.0, TrafficState.MEDIUM: 1.2}
        )


def test_cost_config_rejects_nonpositive_traffic_multiplier() -> None:
    with pytest.raises(ValueError, match="traffic_multiplier"):
        CostConfig(
            traffic_multiplier={
                TrafficState.LOW: 1.0,
                TrafficState.MEDIUM: 1.0,
                TrafficState.HIGH: 0.0,
            }
        )


# ---------------------------------------------------------------------------
# base_time
# ---------------------------------------------------------------------------

def test_base_time() -> None:
    model = _model()
    road = model._graph.road("A", "B")
    assert road is not None
    assert model.base_time(road) == pytest.approx(150.0 / 30.0)


# ---------------------------------------------------------------------------
# Per-factor behaviour (deterministic beliefs, no fallback reliance)
# ---------------------------------------------------------------------------

def test_cost_open_low_is_base_time() -> None:
    model = _model(
        status_beliefs={("A", "B"): _one_hot_status(RoadStatus.OPEN)},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
    )
    assert model.edge_cost("A", "B") == pytest.approx(5.0)


def test_cost_congested_low_applies_congestion_multiplier() -> None:
    model = _model(
        status_beliefs={("A", "B"): _one_hot_status(RoadStatus.CONGESTED)},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
    )
    assert model.edge_cost("A", "B") == pytest.approx(
        5.0 * CONGESTION_MULTIPLIER
    )


def test_cost_open_high_applies_traffic_multiplier() -> None:
    model = _model(
        status_beliefs={("A", "B"): _one_hot_status(RoadStatus.OPEN)},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.HIGH)},
    )
    assert model.edge_cost("A", "B") == pytest.approx(
        5.0 * TRAFFIC_MULTIPLIER[TrafficState.HIGH]
    )


def test_cost_combined_multipliers() -> None:
    model = _model(
        status_beliefs={("A", "B"): _one_hot_status(RoadStatus.CONGESTED)},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.HIGH)},
    )
    expected = 5.0 * CONGESTION_MULTIPLIER * TRAFFIC_MULTIPLIER[TrafficState.HIGH]
    assert model.edge_cost("A", "B") == pytest.approx(expected)


def test_cost_probabilistic_status_uses_expected_congestion() -> None:
    # P(Congested) = 0.5, P(Blocked) = 0.3 (below threshold), P(Open) = 0.2
    status = {
        RoadStatus.OPEN: 0.2,
        RoadStatus.CONGESTED: 0.5,
        RoadStatus.BLOCKED: 0.3,
    }
    model = _model(
        status_beliefs={("A", "B"): status},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
    )
    expected = 5.0 * (1.0 + (CONGESTION_MULTIPLIER - 1.0) * 0.5)
    assert model.edge_cost("A", "B") == pytest.approx(expected)


def test_cost_probabilistic_traffic_uses_expected_multiplier() -> None:
    traffic = {
        TrafficState.LOW: 0.5,
        TrafficState.MEDIUM: 0.3,
        TrafficState.HIGH: 0.2,
    }
    model = _model(
        status_beliefs={("A", "B"): _one_hot_status(RoadStatus.OPEN)},
        traffic_beliefs={("A", "B"): traffic},
    )
    expected = 5.0 * (
        0.5 * TRAFFIC_MULTIPLIER[TrafficState.LOW]
        + 0.3 * TRAFFIC_MULTIPLIER[TrafficState.MEDIUM]
        + 0.2 * TRAFFIC_MULTIPLIER[TrafficState.HIGH]
    )
    assert model.edge_cost("A", "B") == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Impassability
# ---------------------------------------------------------------------------

def test_blocked_above_threshold_is_impassable() -> None:
    status = {
        RoadStatus.OPEN: 0.1,
        RoadStatus.CONGESTED: 0.1,
        RoadStatus.BLOCKED: 0.8,
    }
    model = _model(
        status_beliefs={("A", "B"): status},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
    )
    assert model.edge_cost("A", "B") is None
    assert model.is_passable("A", "B") is False


def test_blocked_at_threshold_is_passable() -> None:
    """P(Blocked) exactly equal to the threshold is passable (strict >).

    Threshold-agnostic: builds a belief whose P(Blocked) == BLOCKED_RISK_THRESHOLD
    exactly, whatever that constant is. Written this way so recalibration of
    BLOCKED_RISK_THRESHOLD does not silently invalidate the test with an
    unrelated "belief sums to 1.0 + Δ" failure.
    """
    status = {
        RoadStatus.OPEN: 0.0,
        RoadStatus.CONGESTED: 1.0 - BLOCKED_RISK_THRESHOLD,
        RoadStatus.BLOCKED: BLOCKED_RISK_THRESHOLD,
    }
    # Sanity: this belief is valid (sums to 1.0) for any threshold in (0, 1).
    assert sum(status.values()) == pytest.approx(1.0)

    model = _model(
        status_beliefs={("A", "B"): status},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
    )
    assert model.edge_cost("A", "B") is not None
    assert model.is_passable("A", "B") is True


def test_custom_threshold_tightens_passability() -> None:
    status = {
        RoadStatus.OPEN: 0.4,
        RoadStatus.CONGESTED: 0.4,
        RoadStatus.BLOCKED: 0.2,
    }
    strict = CostConfig(blocked_risk_threshold=0.15)
    model = _model(
        status_beliefs={("A", "B"): status},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
        config=strict,
    )
    assert model.edge_cost("A", "B") is None


# ---------------------------------------------------------------------------
# Fallbacks
# ---------------------------------------------------------------------------

def test_missing_beliefs_fall_back_to_fallbacks() -> None:
    fallback_status = {
        RoadStatus.OPEN: 0.6,
        RoadStatus.CONGESTED: 0.3,
        RoadStatus.BLOCKED: 0.1,
    }
    fallback_traffic = {
        TrafficState.LOW: 0.4,
        TrafficState.MEDIUM: 0.4,
        TrafficState.HIGH: 0.2,
    }
    model = _model(
        status_fallback=fallback_status,
        traffic_fallback=fallback_traffic,
    )
    expected = 5.0 * (1.0 + (CONGESTION_MULTIPLIER - 1.0) * 0.3) * (
        0.4 * TRAFFIC_MULTIPLIER[TrafficState.LOW]
        + 0.4 * TRAFFIC_MULTIPLIER[TrafficState.MEDIUM]
        + 0.2 * TRAFFIC_MULTIPLIER[TrafficState.HIGH]
    )
    assert model.edge_cost("A", "B") == pytest.approx(expected)


def test_blocked_fallback_makes_edges_impassable() -> None:
    blocked_fallback = {
        RoadStatus.OPEN: 0.05,
        RoadStatus.CONGESTED: 0.05,
        RoadStatus.BLOCKED: 0.90,
    }
    model = _model(status_fallback=blocked_fallback)
    assert model.edge_cost("A", "B") is None


# ---------------------------------------------------------------------------
# Caller errors
# ---------------------------------------------------------------------------

def test_unknown_edge_raises_KeyError() -> None:
    model = _model()
    with pytest.raises(KeyError, match="no road"):
        model.edge_cost("A", "Z")
    with pytest.raises(KeyError, match="no road"):
        model.edge_cost("B", "A")  # reverse edge does not exist


# ---------------------------------------------------------------------------
# Belief validation at construction
# ---------------------------------------------------------------------------

def test_init_rejects_unnormalised_status_belief() -> None:
    bad = {RoadStatus.OPEN: 0.5, RoadStatus.CONGESTED: 0.3, RoadStatus.BLOCKED: 0.3}
    with pytest.raises(ValueError, match="sums to"):
        _model(status_beliefs={("A", "B"): bad})


def test_init_rejects_missing_enum_key_in_belief() -> None:
    bad = {RoadStatus.OPEN: 1.0, RoadStatus.CONGESTED: 0.0}  # Blocked missing
    with pytest.raises(ValueError, match="missing keys"):
        _model(status_beliefs={("A", "B"): bad})


def test_init_rejects_out_of_range_probability() -> None:
    bad = {RoadStatus.OPEN: 1.2, RoadStatus.CONGESTED: -0.1, RoadStatus.BLOCKED: -0.1}
    with pytest.raises(ValueError, match="must be in"):
        _model(status_beliefs={("A", "B"): bad})


# ---------------------------------------------------------------------------
# Determinism / caching
# ---------------------------------------------------------------------------

def test_edge_cost_deterministic_across_repeated_calls() -> None:
    model = _model(
        status_beliefs={("A", "B"): _one_hot_status(RoadStatus.CONGESTED)},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.MEDIUM)},
    )
    first = model.edge_cost("A", "B")
    second = model.edge_cost("A", "B")
    assert first == second
    assert math.isfinite(first)


# ---------------------------------------------------------------------------
# Orchestrator on the tiny fixture
# ---------------------------------------------------------------------------

def test_build_edge_cost_model_on_tiny(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    model = build_edge_cost_model(scenario)
    # Every graph edge must answer the query without raising.
    for node in scenario.graph.nodes_iter():
        for dst, _ in scenario.graph.neighbors(node.id):
            value = model.edge_cost(node.id, dst)
            assert value is None or value > 0.0


def test_build_edge_cost_model_flags_h1_n3_blocked(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    model = build_edge_cost_model(scenario)
    # Stage 4 smoke test: H1->N3 and N3->H1 have P(Blocked) ≈ 0.998
    assert model.edge_cost("H1", "N3") is None
    assert model.edge_cost("N3", "H1") is None


def test_build_edge_cost_model_uses_marginal_prior_for_silent_edges(
    tiny_dir: Path,
) -> None:
    scenario = build_scenario(tiny_dir)
    model = build_edge_cost_model(scenario)
    # (N1, N4) has no reports in the tiny fixture → falls back to marginal
    # prior; must be passable under the default threshold (0.5).
    cost = model.edge_cost("N1", "N4")
    assert cost is not None and cost > 0.0


def test_build_edge_cost_model_respects_custom_config(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    strict = CostConfig(blocked_risk_threshold=0.10)
    model = build_edge_cost_model(scenario, config=strict)
    # With a tight threshold, the fallback (P(Blocked) = 0.135) now blocks
    # every edge that has no explicit reports.
    assert model.edge_cost("N1", "N4") is None

# ---------------------------------------------------------------------------
# Threshold calibration (Stage 6 close-out, threshold = 0.55)
# ---------------------------------------------------------------------------

def test_default_threshold_calibration(tiny_dir: Path) -> None:
    """Outcome of the 0.55 calibration, not the raw constant.

    The calibration was chosen so that:
      * N1→N2 (P(Blocked) = 0.527) stays **passable** → graph stays connected;
      * H1→N3 (P(Blocked) ≈ 0.998) remains **blocked** → safety preserved.

    Asserting the *outcome* (rather than the numeric constant) lets a future
    re-calibration that preserves the same behaviour still pass — but any
    change that breaks connectivity or admits H1→N3 will fail loudly.
    """
    scenario = build_scenario(tiny_dir)
    model = build_edge_cost_model(scenario)

    # Borderline: passable under the calibrated default.
    assert model.edge_cost("N1", "N2") is not None
    # Safety: near-certain blocked stays blocked, in both directions.
    assert model.edge_cost("H1", "N3") is None
    assert model.edge_cost("N3", "H1") is None


def test_default_threshold_connection_preserved(tiny_dir: Path) -> None:
    """With the calibrated default, N1 can reach N2 (graph is connected)."""
    from src.planning.travel_time import CostConfig

    scenario = build_scenario(tiny_dir)
    model = build_edge_cost_model(scenario)

    # Every edge in the graph is either passable or (intentionally) blocked;
    # the borderline N1→N2 is passable.
    assert model.is_passable("N1", "N2") is True
    assert model.is_passable("N2", "N1") is True

    # The old 0.50 threshold would disconnect N1 from N2.
    strict = build_edge_cost_model(
        scenario, config=CostConfig(blocked_risk_threshold=0.50)
    )
    assert strict.is_passable("N1", "N2") is False


def test_default_threshold_is_documented_value() -> None:
    """Lock in the documented calibration value (report §Assumptions).

    If someone changes the default, the report's claim becomes false unless
    the value is updated there too. This test makes the coupling explicit.
    """
    from src.config import BLOCKED_RISK_THRESHOLD
    assert BLOCKED_RISK_THRESHOLD == 0.55


def test_build_edge_cost_model_n1_n2_is_borderline_blocked(
    tiny_dir: Path,
) -> None:
    """Document N1→N2's borderline status: P(Blocked) = 0.527.

    N1→N2 is exactly the kind of case the report's sensitivity section
    should discuss: small threshold changes flip this edge, and the
    flip has routing consequences (it disconnects N1 from the N2-side
    of the graph). Locking the current default behaviour here makes any
    future threshold change visibly affect the test suite.
    """
    from src.config import BLOCKED_RISK_THRESHOLD
    scenario = build_scenario(tiny_dir)
    model = build_edge_cost_model(scenario)

    if BLOCKED_RISK_THRESHOLD < 0.527:
        assert model.edge_cost("N1", "N2") is None
    else:
        assert model.edge_cost("N1", "N2") is not None


def test_build_edge_cost_model_threshold_flips_n1_n2(
    tiny_dir: Path,
) -> None:
    """N1→N2 is passable at threshold 0.55, impassable at 0.50.

    This is the sensitivity check for the report: a 0.05 change in the
    threshold flips one edge, which flips the connectivity of the graph.
    """
    scenario = build_scenario(tiny_dir)

    strict = build_edge_cost_model(
        scenario, config=CostConfig(blocked_risk_threshold=0.50)
    )
    assert strict.edge_cost("N1", "N2") is None

    lenient = build_edge_cost_model(
        scenario, config=CostConfig(blocked_risk_threshold=0.55)
    )
    assert lenient.edge_cost("N1", "N2") is not None
    # N2→N1 is unaffected (its P(Blocked) is ≈ 0.001).
    assert lenient.edge_cost("N2", "N1") is not None
    assert strict.edge_cost("N2", "N1") is not None

def test_blocked_just_above_threshold_is_impassable() -> None:
    """P(Blocked) = threshold + ε is impassable; complements the boundary test.

    Threshold-agnostic: adjusts the OPEN probability to absorb the shift so
    the belief stays normalised.
    """
    epsilon = 1e-6
    # Only meaningful if the threshold + ε is still a valid probability.
    assert BLOCKED_RISK_THRESHOLD + epsilon < 1.0

    status = {
        RoadStatus.OPEN: 0.0,
        RoadStatus.CONGESTED: 1.0 - (BLOCKED_RISK_THRESHOLD + epsilon),
        RoadStatus.BLOCKED: BLOCKED_RISK_THRESHOLD + epsilon,
    }
    assert sum(status.values()) == pytest.approx(1.0)

    model = _model(
        status_beliefs={("A", "B"): status},
        traffic_beliefs={("A", "B"): _one_hot_traffic(TrafficState.LOW)},
    )
    assert model.edge_cost("A", "B") is None
