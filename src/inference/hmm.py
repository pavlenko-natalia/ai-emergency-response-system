"""Hidden Markov Model inference over historical traffic sequences.

Model
-----
Discrete-emission HMM with 3 hidden states (``TrafficState.LOW/MEDIUM/HIGH``)
and 3 emission symbols (the same alphabet). Parameters come from
``traffic_probabilities.json`` (loaded in Stage 2).

Two passes are provided:

* :func:`forward` — **batch** filter over a fixed sequence, run **once**
  per road, not online. Returns the filtered posterior ``P(X_t | o_1..o_t)``
  at every timestep.
* :func:`viterbi` — most-likely state sequence (max-product DP), diagnostic
  only; not used by the planner.

Both passes operate in log-space with max-subtraction and per-step
normalisation, which prevents underflow on long sequences (e.g. 1000+
observations).

:func:`stationary` returns the stationary distribution of the transition
matrix, used by Stage 6 as a fallback when a road has no observations.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence

from src.domain.entities import TrafficState
from src.domain.scenario import HMMParameters

logger = logging.getLogger(__name__)

_NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Log-space helpers
# ---------------------------------------------------------------------------

def _safe_log(p: float) -> float:
    """``log(p)`` that maps ``p <= 0`` to ``-inf`` instead of raising."""
    return _NEG_INF if p <= 0.0 else math.log(p)


def _logsumexp(values: Sequence[float]) -> float:
    """Numerically stable ``log(Σ exp(v_i))``.

    Returns ``-inf`` if every input is ``-inf`` (no hypothesis has nonzero
    probability under the current state).
    """
    m = max(values)
    if m == _NEG_INF:
        return _NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in values))


def _normalise(log_vec: dict[TrafficState, float]) -> dict[TrafficState, float]:
    """Convert unnormalised log-values into a probability distribution."""
    m = max(log_vec.values())
    if m == _NEG_INF:
        raise ValueError(
            "HMM forward: all alpha values are -inf — the observation "
            "sequence is impossible under every initial state"
        )
    post = {s: math.exp(lp - m) for s, lp in log_vec.items()}
    total = sum(post.values())
    return {s: p / total for s, p in post.items()}


# ---------------------------------------------------------------------------
# Forward algorithm
# ---------------------------------------------------------------------------

def forward(
    observations: Sequence[TrafficState],
    params: HMMParameters,
) -> list[dict[TrafficState, float]]:
    """Run the forward algorithm; return filtered posterior at each step.

    Returns a list of length ``len(observations)``; each element is a
    probability distribution over ``TrafficState``. Empty ``observations``
    returns ``[]``.
    """
    if not observations:
        return []

    log_alpha: dict[TrafficState, float] = {
        s: _safe_log(params.initial[s])
        + _safe_log(params.emission[s][observations[0]])
        for s in TrafficState
    }
    result: list[dict[TrafficState, float]] = [_normalise(log_alpha)]

    for obs in observations[1:]:
        new_alpha: dict[TrafficState, float] = {}
        for s2 in TrafficState:
            candidates = [
                log_alpha[s1] + _safe_log(params.transition[s1][s2])
                for s1 in TrafficState
            ]
            new_alpha[s2] = (
                _safe_log(params.emission[s2][obs]) + _logsumexp(candidates)
            )
        log_alpha = new_alpha
        result.append(_normalise(log_alpha))
    return result


def last_posterior(
    observations: Sequence[TrafficState],
    params: HMMParameters,
) -> dict[TrafficState, float]:
    """Filtered posterior at the final timestep; the Stage 6 traffic belief."""
    if not observations:
        raise ValueError("last_posterior: observations must not be empty")
    return forward(observations, params)[-1]


# ---------------------------------------------------------------------------
# Stationary distribution
# ---------------------------------------------------------------------------

def stationary(params: HMMParameters) -> dict[TrafficState, float]:
    """Stationary distribution π of the transition matrix: π · T = π.

    Computed by power iteration from a uniform starting distribution.
    Converges in well under 100 iterations for any realistic traffic chain
    (all provided rows have diagonal ≥ 0.70); capped at 10,000 for safety.

    The starting distribution is uniform rather than ``params.initial`` so
    the result depends only on ``transition``. For ergodic chains this is
    the same limit; for degenerate chains it is still well-defined.
    """
    pi: dict[TrafficState, float] = {
        s: 1.0 / len(TrafficState) for s in TrafficState
    }
    for _ in range(10_000):
        new_pi: dict[TrafficState, float] = {s2: 0.0 for s2 in TrafficState}
        for s1 in TrafficState:
            for s2 in TrafficState:
                new_pi[s2] += pi[s1] * params.transition[s1][s2]
        delta = max(abs(new_pi[s] - pi[s]) for s in TrafficState)
        pi = new_pi
        if delta < 1e-12:
            break

    total = sum(pi.values())
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(
            f"stationary: degenerate transition (sum={total!r}); "
            "cannot produce a valid distribution"
        )
    return {s: p / total for s, p in pi.items()}


# ---------------------------------------------------------------------------
# Viterbi (diagnostic)
# ---------------------------------------------------------------------------

def viterbi(
    observations: Sequence[TrafficState],
    params: HMMParameters,
) -> list[TrafficState]:
    """Most-likely hidden-state sequence (max-product DP with backpointers)."""
    if not observations:
        return []

    log_delta: dict[TrafficState, float] = {
        s: _safe_log(params.initial[s])
        + _safe_log(params.emission[s][observations[0]])
        for s in TrafficState
    }
    backpointers: list[dict[TrafficState, TrafficState]] = []

    for obs in observations[1:]:
        new_delta: dict[TrafficState, float] = {}
        new_bp: dict[TrafficState, TrafficState] = {}
        for s2 in TrafficState:
            best_s1 = max(
                TrafficState,
                key=lambda s1: log_delta[s1]
                + _safe_log(params.transition[s1][s2]),
            )
            new_delta[s2] = (
                log_delta[best_s1]
                + _safe_log(params.transition[best_s1][s2])
                + _safe_log(params.emission[s2][obs])
            )
            new_bp[s2] = best_s1
        log_delta = new_delta
        backpointers.append(new_bp)

    best_last = max(TrafficState, key=lambda s: log_delta[s])
    path: list[TrafficState] = [best_last]
    for bp in reversed(backpointers):
        path.append(bp[path[-1]])
    path.reverse()
    return path