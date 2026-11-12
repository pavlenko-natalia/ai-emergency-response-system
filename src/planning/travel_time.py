"""Deterministic edge-cost model combining Bayesian and HMM beliefs.

Formula (per directed edge ``(u, v)`` with an existing road):

    base_time    = distance / speed                             [seconds]
    cong_mult    = 1 + (CONGESTION_MULTIPLIER - 1) · P(Congested)
    traffic_mult = Σ_t P(t) · TRAFFIC_MULTIPLIER[t]
    edge_cost    = base_time · cong_mult · traffic_mult

A road is treated as **impassable** (``edge_cost`` returns ``None``) when its
status belief has ``P(Blocked) > blocked_risk_threshold``. The threshold is
strict: equal to the threshold is still passable (documented by a test).

Beliefs are looked up per edge; edges without an explicit belief fall back to
the caller-supplied ``status_fallback`` / ``traffic_fallback``. The model is
immutable after construction — constructing a new one is required to reflect
updated beliefs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from src.config import (
    BLOCKED_RISK_THRESHOLD,
    CONGESTION_MULTIPLIER,
    TRAFFIC_MULTIPLIER,
)
from src.domain.entities import Road, RoadStatus, TrafficState
from src.domain.graph import Graph
from src.domain.scenario import Scenario
from src.inference.bayes import infer_all_roads, status_prior
from src.inference.hmm import last_posterior, stationary

_PROB_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CostConfig:
    """Knobs for the edge-cost formula.

    Defaults are the module-level constants in ``src.config``. Override for
    ablation, sensitivity analysis, or a scenario-specific tuning.
    """

    congestion_multiplier: float = CONGESTION_MULTIPLIER
    traffic_multiplier: dict[TrafficState, float] = field(
        default_factory=lambda: dict(TRAFFIC_MULTIPLIER)
    )
    blocked_risk_threshold: float = BLOCKED_RISK_THRESHOLD

    def __post_init__(self) -> None:
        if self.congestion_multiplier < 1.0:
            raise ValueError(
                f"congestion_multiplier must be >= 1.0, got "
                f"{self.congestion_multiplier!r}"
            )
        if not (0.0 < self.blocked_risk_threshold < 1.0):
            raise ValueError(
                f"blocked_risk_threshold must be in (0, 1), got "
                f"{self.blocked_risk_threshold!r}"
            )
        missing = set(TrafficState) - set(self.traffic_multiplier)
        if missing:
            raise ValueError(
                f"traffic_multiplier missing states: "
                f"{sorted(s.value for s in missing)}"
            )
        for state, mult in self.traffic_multiplier.items():
            if not math.isfinite(mult) or mult <= 0.0:
                raise ValueError(
                    f"traffic_multiplier[{state.value}] must be a finite "
                    f"positive number, got {mult!r}"
                )


# ---------------------------------------------------------------------------
# Belief validation (defensive — the caller usually passes Stage 4/5 output)
# ---------------------------------------------------------------------------

def _validate_belief(
    belief: dict,
    enum_cls: type,
    *,
    context: str,
) -> None:
    missing = set(enum_cls) - set(belief)
    if missing:
        raise ValueError(
            f"{context}: belief missing keys "
            f"{sorted(m.value for m in missing)}"
        )
    for key, p in belief.items():
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(
                f"{context}: probability for {key.value} must be in [0, 1], "
                f"got {p!r}"
            )
    total = sum(belief.values())
    if abs(total - 1.0) > _PROB_TOLERANCE:
        raise ValueError(
            f"{context}: belief sums to {total!r}, expected 1.0 ± "
            f"{_PROB_TOLERANCE}"
        )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class EdgeCostModel:
    """Immutable per-edge cost accessor.

    Raises
    ------
    KeyError
        If ``edge_cost(src, dst)`` is called for a pair that is not a road in
        the graph. This is a caller bug — A* iterates ``graph.neighbors(u)``,
        which only yields existing edges.

    Returns
    -------
    float
        Positive seconds to traverse the edge.
    None
        The edge is impassable (``P(Blocked) > threshold``).
    """

    __slots__ = (
        "_graph", "_status", "_traffic",
        "_status_fallback", "_traffic_fallback",
        "_cfg", "_traffic_mult", "_cache",
    )

    def __init__(
        self,
        graph: Graph,
        status_beliefs: dict[tuple[str, str], dict[RoadStatus, float]],
        traffic_beliefs: dict[tuple[str, str], dict[TrafficState, float]],
        status_fallback: dict[RoadStatus, float],
        traffic_fallback: dict[TrafficState, float],
        config: CostConfig | None = None,
    ) -> None:
        _validate_belief(status_fallback, RoadStatus, context="status_fallback")
        _validate_belief(traffic_fallback, TrafficState, context="traffic_fallback")
        for edge, belief in status_beliefs.items():
            _validate_belief(
                belief, RoadStatus, context=f"status_beliefs[{edge!r}]"
            )
        for edge, belief in traffic_beliefs.items():
            _validate_belief(
                belief, TrafficState, context=f"traffic_beliefs[{edge!r}]"
            )

        self._graph = graph
        self._status = status_beliefs
        self._traffic = traffic_beliefs
        self._status_fallback = status_fallback
        self._traffic_fallback = traffic_fallback
        self._cfg = config or CostConfig()
        # Defensive copy: config is frozen but its dict is not.
        self._traffic_mult = dict(self._cfg.traffic_multiplier)
        self._cache: dict[tuple[str, str], float | None] = {}

    # -- public API --------------------------------------------------------

    def base_time(self, road: Road) -> float:
        """Free-flow traversal time in seconds (``distance / speed``)."""
        return road.distance / road.speed

    def edge_cost(self, src: str, dst: str) -> float | None:
        """Seconds to traverse ``src -> dst``; ``None`` if impassable."""
        road = self._graph.road(src, dst)
        if road is None:
            raise KeyError(
                f"edge_cost: no road {src!r} -> {dst!r} in graph"
            )

        key = (src, dst)
        if key in self._cache:
            return self._cache[key]

        status = self._status.get(key, self._status_fallback)
        if status[RoadStatus.BLOCKED] > self._cfg.blocked_risk_threshold:
            self._cache[key] = None
            return None

        cong_mult = 1.0 + (
            self._cfg.congestion_multiplier - 1.0
        ) * status[RoadStatus.CONGESTED]

        traffic = self._traffic.get(key, self._traffic_fallback)
        traffic_mult = sum(
            traffic[state] * self._traffic_mult[state]
            for state in TrafficState
        )

        cost = self.base_time(road) * cong_mult * traffic_mult
        self._cache[key] = cost
        return cost

    def is_passable(self, src: str, dst: str) -> bool:
        """``True`` iff ``edge_cost`` returns a finite positive number."""
        return self.edge_cost(src, dst) is not None

    def clear_cache(self) -> None:
        """Drop cached costs; required only if beliefs are externally mutated."""
        self._cache.clear()


# ---------------------------------------------------------------------------
# Convenience orchestrator
# ---------------------------------------------------------------------------

def build_edge_cost_model(
    scenario: Scenario,
    config: CostConfig | None = None,
) -> EdgeCostModel:
    """Build a fully populated :class:`EdgeCostModel` from a scenario.

    Runs Stage 4 (Bayes) and Stage 5 (HMM) to produce per-edge beliefs,
    then wires the marginal status prior and the stationary traffic
    distribution as fallbacks for edges without explicit evidence.

    Reports on unknown edges are skipped by ``infer_all_roads``; observations
    on unknown edges are simply never looked up.
    """
    status_beliefs = infer_all_roads(scenario)
    traffic_beliefs = {
        edge: last_posterior(seq, scenario.hmm)
        for edge, seq in scenario.observed_traffic.items()
    }
    return EdgeCostModel(
        graph=scenario.graph,
        status_beliefs=status_beliefs,
        traffic_beliefs=traffic_beliefs,
        status_fallback=status_prior(None, scenario.road_cpt),
        traffic_fallback=stationary(scenario.hmm),
        config=config,
    )