"""Unit tests for src.inference.hmm (Stage 5)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.domain.entities import TrafficState
from src.domain.scenario import HMMParameters
from src.inference.hmm import forward, last_posterior, stationary, viterbi
from src.io.loader import load_scenario


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _params(tiny_dir: Path) -> HMMParameters:
    return load_scenario(tiny_dir).hmm


def _uniform_params() -> HMMParameters:
    uniform = {s: 1.0 / 3.0 for s in TrafficState}
    return HMMParameters(
        initial=dict(uniform),
        transition={s: dict(uniform) for s in TrafficState},
        emission={s: dict(uniform) for s in TrafficState},
    )


def _deterministic_emission_params() -> HMMParameters:
    uniform = {s: 1.0 / 3.0 for s in TrafficState}

    def one_hot(k: TrafficState) -> dict[TrafficState, float]:
        return {s: (1.0 if s == k else 0.0) for s in TrafficState}

    return HMMParameters(
        initial=dict(uniform),
        transition={s: dict(uniform) for s in TrafficState},
        emission={s: one_hot(s) for s in TrafficState},
    )


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------

def test_forward_empty_returns_empty(tiny_dir: Path) -> None:
    assert forward([], _params(tiny_dir)) == []


def test_forward_single_step_matches_definition(tiny_dir: Path) -> None:
    """Step 1 = normalise(initial · emission[:, obs_1])."""
    params = _params(tiny_dir)
    result = forward([TrafficState.LOW], params)
    assert len(result) == 1
    expected = {
        s: params.initial[s] * params.emission[s][TrafficState.LOW]
        for s in TrafficState
    }
    total = sum(expected.values())
    expected = {s: p / total for s, p in expected.items()}
    for s in TrafficState:
        assert result[0][s] == pytest.approx(expected[s], rel=1e-9)


def test_forward_two_steps_matches_definition(tiny_dir: Path) -> None:
    """Validate the recursion against the mathematical definition, not constants.

    alpha_1(s)        = initial(s) · emission(s, o_1)
    alpha_t(s)        ∝ emission(s, o_t) · Σ_{s'} alpha_{t-1}(s') · T(s', s)
    Each step is re-normalised; normalisation constant cancels at the next step.
    """
    params = _params(tiny_dir)
    obs = [TrafficState.LOW, TrafficState.MEDIUM]
    result = forward(obs, params)

    alpha1 = {
        s: params.initial[s] * params.emission[s][obs[0]] for s in TrafficState
    }
    t1 = sum(alpha1.values())
    alpha1 = {s: p / t1 for s, p in alpha1.items()}

    alpha2_unnorm: dict[TrafficState, float] = {}
    for s2 in TrafficState:
        acc = sum(alpha1[s1] * params.transition[s1][s2] for s1 in TrafficState)
        alpha2_unnorm[s2] = acc * params.emission[s2][obs[1]]
    t2 = sum(alpha2_unnorm.values())
    alpha2 = {s: p / t2 for s, p in alpha2_unnorm.items()}

    for s in TrafficState:
        assert result[0][s] == pytest.approx(alpha1[s], rel=1e-9)
        assert result[1][s] == pytest.approx(alpha2[s], rel=1e-9)


@pytest.mark.parametrize("length", [1, 2, 3, 10, 50])
def test_forward_every_step_sums_to_one(tiny_dir: Path, length: int) -> None:
    params = _params(tiny_dir)
    obs = [TrafficState.LOW, TrafficState.MEDIUM, TrafficState.HIGH] * length
    result = forward(obs, params)
    assert len(result) == len(obs)
    for step in result:
        assert sum(step.values()) == pytest.approx(1.0, abs=1e-9)
        for p in step.values():
            assert 0.0 <= p <= 1.0
            assert math.isfinite(p)


def test_forward_long_sequence_no_underflow(tiny_dir: Path) -> None:
    """1000 identical observations must not underflow to NaN/0."""
    params = _params(tiny_dir)
    obs = [TrafficState.HIGH] * 1000
    result = forward(obs, params)
    assert len(result) == 1000
    for step in result:
        assert sum(step.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(math.isfinite(p) for p in step.values())


# ---------------------------------------------------------------------------
# last_posterior
# ---------------------------------------------------------------------------

def test_last_posterior_equals_forward_last(tiny_dir: Path) -> None:
    params = _params(tiny_dir)
    obs = [TrafficState.LOW, TrafficState.MEDIUM, TrafficState.HIGH]
    assert last_posterior(obs, params) == forward(obs, params)[-1]


def test_last_posterior_empty_raises(tiny_dir: Path) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        last_posterior([], _params(tiny_dir))


def test_last_posterior_tiny_fixture_sequence(tiny_dir: Path) -> None:
    """Sequence from the tiny fixture's (H2, N8) edge."""
    params = _params(tiny_dir)
    obs = [
        TrafficState.LOW,
        TrafficState.MEDIUM,
        TrafficState.HIGH,
        TrafficState.MEDIUM,
        TrafficState.HIGH,
    ]
    post = last_posterior(obs, params)
    assert sum(post.values()) == pytest.approx(1.0, abs=1e-9)
    for p in post.values():
        assert 0.0 <= p <= 1.0


# ---------------------------------------------------------------------------
# stationary
# ---------------------------------------------------------------------------

def test_stationary_uniform_transition_is_uniform() -> None:
    pi = stationary(_uniform_params())
    for s in TrafficState:
        assert pi[s] == pytest.approx(1.0 / 3.0, abs=1e-9)


def test_stationary_sums_to_one(tiny_dir: Path) -> None:
    pi = stationary(_params(tiny_dir))
    assert sum(pi.values()) == pytest.approx(1.0, abs=1e-9)
    for p in pi.values():
        assert 0.0 <= p <= 1.0


def test_stationary_is_fixed_point(tiny_dir: Path) -> None:
    """π · T = π within tolerance."""
    params = _params(tiny_dir)
    pi = stationary(params)
    check: dict[TrafficState, float] = {s2: 0.0 for s2 in TrafficState}
    for s1 in TrafficState:
        for s2 in TrafficState:
            check[s2] += pi[s1] * params.transition[s1][s2]
    for s in TrafficState:
        assert check[s] == pytest.approx(pi[s], abs=1e-9)


def test_stationary_absorbing_state() -> None:
    """If every row transitions to LOW with certainty, π has all mass on LOW."""
    to_low = {s: (1.0 if s == TrafficState.LOW else 0.0) for s in TrafficState}
    transition = {s: dict(to_low) for s in TrafficState}
    uniform = {s: 1.0 / 3.0 for s in TrafficState}
    params = HMMParameters(
        initial=dict(uniform),
        transition=transition,
        emission={s: dict(uniform) for s in TrafficState},
    )
    pi = stationary(params)
    assert pi[TrafficState.LOW] == pytest.approx(1.0, abs=1e-6)
    assert pi[TrafficState.MEDIUM] == pytest.approx(0.0, abs=1e-6)
    assert pi[TrafficState.HIGH] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# viterbi
# ---------------------------------------------------------------------------

def test_viterbi_empty_returns_empty(tiny_dir: Path) -> None:
    assert viterbi([], _params(tiny_dir)) == []


def test_viterbi_length_matches_observations(tiny_dir: Path) -> None:
    params = _params(tiny_dir)
    obs = [TrafficState.LOW, TrafficState.MEDIUM, TrafficState.HIGH]
    path = viterbi(obs, params)
    assert len(path) == len(obs)
    for s in path:
        assert isinstance(s, TrafficState)


def test_viterbi_deterministic_emission_recovers_states() -> None:
    """With identity emission, only paths equal to the observations are possible."""
    params = _deterministic_emission_params()
    obs = [
        TrafficState.LOW,
        TrafficState.MEDIUM,
        TrafficState.HIGH,
        TrafficState.LOW,
    ]
    assert viterbi(obs, params) == obs


def test_viterbi_all_same_observation(tiny_dir: Path) -> None:
    params = _params(tiny_dir)
    obs = [TrafficState.LOW] * 5
    path = viterbi(obs, params)
    assert len(path) == 5
    assert all(isinstance(s, TrafficState) for s in path)