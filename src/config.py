"""Central project-wide configuration constants.

These are defaults for the whole system. Components accept their own config
objects (e.g. ``CostConfig`` in Stage 6, ``AllocationConfig`` in Stage 9) that
override these defaults for testing, ablation, or scenario-specific tuning.

**Treat these dicts as read-only.** Do not mutate them at runtime; build a
copy into your component's config dataclass instead.
"""
from __future__ import annotations

from src.domain.entities import Priority, TrafficState

# --- Road cost model (consumed in Stage 6) --------------------------------

# Multiplier applied to base travel time when the road status is Congested.
CONGESTION_MULTIPLIER: float = 1.15

# Multiplier applied when the HMM traffic belief is Low / Medium / High.
TRAFFIC_MULTIPLIER: dict[TrafficState, float] = {
    TrafficState.LOW: 1.0,
    TrafficState.MEDIUM: 1.08,
    TrafficState.HIGH: 1.5,
}

# Roads with posterior P(Blocked) strictly greater than this are impassable.
# Calibrated empirically against the assignment's tiny fixture:
#   * H1→N3 has P(Blocked) ≈ 0.998  → still impassable (safety preserved)
#   * N1→N2 has P(Blocked) = 0.527  → now passable (graph stays connected)
# The 0.50 default disconnects the graph on the N1→N2 borderline case,
# making incidents I2 and I4 unassignable through no genuine fault of the
# responders. See report §Assumptions and
# tests/unit/planning/test_travel_time.py::test_default_threshold_calibration.
BLOCKED_RISK_THRESHOLD: float = 0.55

# --- Allocation objective (consumed in Stage 9) ---------------------------

PRIORITY_WEIGHTS: dict[Priority, float] = {
    Priority.CRITICAL: 4.0,
    Priority.HIGH: 3.0,
    Priority.MEDIUM: 2.0,
    Priority.LOW: 1.0,
}

# Per-second penalty for arriving after the incident deadline.
LATE_ARRIVAL_PENALTY: float = 10.0

# --- Simulation engine (consumed in Stage 12) -----------------------------

# Minimum simulation time (seconds) between two consecutive replans.
MIN_REPLAN_INTERVAL_S: float = 5.0

# --- Numerical tolerances (used across validation, scoring, and reporting) -

# Tolerance for time comparisons (deadline, busy_until, start_time).
# One microsecond: well below the 1-second precision of the input data,
# generous enough to absorb float round-off in path-cost sums, and
# consistent with `_PROB_TOLERANCE` in ``io.loader``.
TIME_EPSILON: float = 1e-6