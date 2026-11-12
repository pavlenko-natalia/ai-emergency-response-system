"""Unit tests for src.inference.bayes (Stage 4)."""
from __future__ import annotations

import dataclasses
import logging
import math
from pathlib import Path

import pytest

from src.domain.entities import (
    ReportSource,
    RoadReport,
    RoadStatus,
    Weather,
)
from src.inference.bayes import (
    infer_all_roads,
    infer_road_status,
    status_prior,
)
from src.io.loader import load_scenario


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cpt(tiny_dir: Path):
    return load_scenario(tiny_dir).road_cpt


def _mk(
    src: str,
    dst: str,
    weather: Weather,
    source: ReportSource,
    status: RoadStatus,
) -> RoadReport:
    return RoadReport(
        src=src, dst=dst, weather=weather, source=source, reported_status=status
    )


# ---------------------------------------------------------------------------
# status_prior
# ---------------------------------------------------------------------------

def test_status_prior_with_weather_direct_lookup(tiny_dir: Path) -> None:
    prior = status_prior(Weather.RAIN, _cpt(tiny_dir))
    assert prior[RoadStatus.OPEN] == pytest.approx(0.60)
    assert prior[RoadStatus.CONGESTED] == pytest.approx(0.30)
    assert prior[RoadStatus.BLOCKED] == pytest.approx(0.10)


def test_status_prior_with_none_marginalises(tiny_dir: Path) -> None:
    prior = status_prior(None, _cpt(tiny_dir))
    # Open: 0.50·0.95 + 0.30·0.60 + 0.20·0.15 = 0.685
    # Congested: 0.50·0.04 + 0.30·0.30 + 0.20·0.35 = 0.18
    # Blocked: 0.50·0.01 + 0.30·0.10 + 0.20·0.50 = 0.135
    assert prior[RoadStatus.OPEN] == pytest.approx(0.685)
    assert prior[RoadStatus.CONGESTED] == pytest.approx(0.18)
    assert prior[RoadStatus.BLOCKED] == pytest.approx(0.135)
    assert sum(prior.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Worked examples
# ---------------------------------------------------------------------------

def test_infer_road_status_rain_blocked_worked_example(tiny_dir: Path) -> None:
    """Hand-computed reference: Rain, Citizen=Blocked, Police=Blocked, Sensor=Congested.

    Prior (Rain):      Open=0.60, Congested=0.30, Blocked=0.10
    Likelihoods:       O: .10·.02·.10=.0002
                       C: .20·.08·.80=.0128
                       B: .70·.90·.07=.0441
    Unnormalised:      O=.00012, C=.00384, B=.00441  (sum=.00837)
    """
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.CITIZEN, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.RAIN, ReportSource.POLICE, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.RAIN, ReportSource.SENSOR, RoadStatus.CONGESTED),
    ]
    post = infer_road_status(reports, _cpt(tiny_dir))
    assert post[RoadStatus.OPEN] == pytest.approx(0.00012 / 0.00837, rel=1e-3)
    assert post[RoadStatus.CONGESTED] == pytest.approx(0.00384 / 0.00837, rel=1e-3)
    assert post[RoadStatus.BLOCKED] == pytest.approx(0.00441 / 0.00837, rel=1e-3)
    assert sum(post.values()) == pytest.approx(1.0)


def test_infer_road_status_storm_all_blocked_is_confident(tiny_dir: Path) -> None:
    reports = [
        _mk("A", "B", Weather.STORM, ReportSource.CITIZEN, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.STORM, ReportSource.POLICE, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.STORM, ReportSource.SENSOR, RoadStatus.BLOCKED),
    ]
    post = infer_road_status(reports, _cpt(tiny_dir))
    assert post[RoadStatus.BLOCKED] > 0.99
    assert sum(post.values()) == pytest.approx(1.0)


def test_infer_road_status_single_report_shifts_posterior(tiny_dir: Path) -> None:
    cpt = _cpt(tiny_dir)
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.POLICE, RoadStatus.BLOCKED)
    ]
    post = infer_road_status(reports, cpt)
    prior = status_prior(Weather.RAIN, cpt)
    assert post[RoadStatus.BLOCKED] > prior[RoadStatus.BLOCKED]
    assert post[RoadStatus.OPEN] < prior[RoadStatus.OPEN]
    assert sum(post.values()) == pytest.approx(1.0)


def test_infer_road_status_no_reports_equals_marginal_prior(tiny_dir: Path) -> None:
    cpt = _cpt(tiny_dir)
    post = infer_road_status([], cpt)
    prior = status_prior(None, cpt)
    for s in RoadStatus:
        assert post[s] == pytest.approx(prior[s], abs=1e-12)


# ---------------------------------------------------------------------------
# Normalisation and numerical stability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_reports", [1, 3, 10, 100, 500])
def test_infer_road_status_sums_to_one_across_lengths(
    tiny_dir: Path, n_reports: int
) -> None:
    cpt = _cpt(tiny_dir)
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.CITIZEN, RoadStatus.BLOCKED)
        for _ in range(n_reports)
    ]
    post = infer_road_status(reports, cpt)
    assert sum(post.values()) == pytest.approx(1.0, abs=1e-9)
    for s in RoadStatus:
        assert post[s] >= 0.0
        assert math.isfinite(post[s])


def test_infer_road_status_long_sequence_no_underflow(tiny_dir: Path) -> None:
    cpt = _cpt(tiny_dir)
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.POLICE, RoadStatus.BLOCKED)
        for _ in range(1000)
    ]
    post = infer_road_status(reports, cpt)
    assert sum(post.values()) == pytest.approx(1.0)
    assert post[RoadStatus.BLOCKED] > 0.999


# ---------------------------------------------------------------------------
# Weather aggregation
# ---------------------------------------------------------------------------

def test_infer_road_status_weather_majority(tiny_dir: Path) -> None:
    """2×Rain + 1×Storm → majority Rain → prior from Rain.

    Likelihoods depend only on reported_status and source, so the result
    matches the all-Rain worked example; if Storm prior were used instead,
    P(Blocked) would be ≈0.83 rather than ≈0.53.
    """
    cpt = _cpt(tiny_dir)
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.CITIZEN, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.RAIN, ReportSource.POLICE, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.STORM, ReportSource.SENSOR, RoadStatus.CONGESTED),
    ]
    post = infer_road_status(reports, cpt)
    assert post[RoadStatus.BLOCKED] == pytest.approx(0.00441 / 0.00837, rel=1e-3)


def test_infer_road_status_weather_tie_falls_back_to_marginal(
    tiny_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """1×Rain + 1×Storm → tie → marginal prior, with warning.

    Prior (marginal):   Open=0.685, Congested=0.18, Blocked=0.135
    Likelihoods:        O=.10·.02=.002, C=.20·.08=.016, B=.70·.90=.63
    Unnormalised:       O=.00137, C=.00288, B=.08505  (sum=.0893)
    """
    cpt = _cpt(tiny_dir)
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.CITIZEN, RoadStatus.BLOCKED),
        _mk("A", "B", Weather.STORM, ReportSource.POLICE, RoadStatus.BLOCKED),
    ]
    with caplog.at_level(logging.WARNING, logger="src.inference.bayes"):
        post = infer_road_status(reports, cpt)
    assert post[RoadStatus.OPEN] == pytest.approx(0.00137 / 0.0893, rel=1e-3)
    assert post[RoadStatus.CONGESTED] == pytest.approx(0.00288 / 0.0893, rel=1e-3)
    assert post[RoadStatus.BLOCKED] == pytest.approx(0.08505 / 0.0893, rel=1e-3)
    assert any("weather" in r.message.lower() for r in caplog.records)


# ---------------------------------------------------------------------------
# Error cases
# ---------------------------------------------------------------------------

def test_infer_road_status_rejects_mixed_edges(tiny_dir: Path) -> None:
    cpt = _cpt(tiny_dir)
    reports = [
        _mk("A", "B", Weather.RAIN, ReportSource.CITIZEN, RoadStatus.BLOCKED),
        _mk("X", "Y", Weather.RAIN, ReportSource.POLICE, RoadStatus.BLOCKED),
    ]
    with pytest.raises(ValueError, match="multiple edges"):
        infer_road_status(reports, cpt)


# ---------------------------------------------------------------------------
# infer_all_roads
# ---------------------------------------------------------------------------

def test_infer_all_roads_tiny(tiny_dir: Path) -> None:
    s = load_scenario(tiny_dir)
    posteriors = infer_all_roads(s)
    # 4 edges with reports in the graph (N2↔N4 is not in the graph).
    assert set(posteriors.keys()) == {
        ("N1", "N2"),
        ("N2", "N1"),
        ("H1", "N3"),
        ("N3", "H1"),
    }
    for edge, post in posteriors.items():
        assert sum(post.values()) == pytest.approx(1.0, abs=1e-9)


def test_infer_all_roads_skips_unknown_edges(tiny_dir: Path) -> None:
    s = load_scenario(tiny_dir)
    posteriors = infer_all_roads(s)
    # tiny fixture contains N2↔N4 reports; both directions must be absent.
    assert ("N2", "N4") not in posteriors
    assert ("N4", "N2") not in posteriors


def test_infer_all_roads_no_reports(tiny_dir: Path) -> None:
    s = load_scenario(tiny_dir)
    s_no_reports = dataclasses.replace(s, road_reports=[])
    assert infer_all_roads(s_no_reports) == {}


def test_infer_road_status_raises_when_all_posteriors_zero() -> None:
        from src.domain.scenario import RoadProbabilityTables

        def one_hot(k: RoadStatus) -> dict[RoadStatus, float]:
            return {s: (1.0 if s == k else 0.0) for s in RoadStatus}

        cpt = RoadProbabilityTables(
            weather_prior={Weather.CLEAR: 1.0, Weather.RAIN: 0.0, Weather.STORM: 0.0},
            status_given_weather={
                Weather.CLEAR: one_hot(RoadStatus.OPEN),
                Weather.RAIN: one_hot(RoadStatus.OPEN),
                Weather.STORM: one_hot(RoadStatus.OPEN),
            },
            citizen={s: one_hot(s) for s in RoadStatus},
            police={s: one_hot(s) for s in RoadStatus},
            sensor={s: one_hot(s) for s in RoadStatus},
        )
        reports = [
            _mk("A", "B", Weather.CLEAR, ReportSource.CITIZEN, RoadStatus.BLOCKED),
            _mk("A", "B", Weather.CLEAR, ReportSource.POLICE, RoadStatus.BLOCKED),
            _mk("A", "B", Weather.CLEAR, ReportSource.SENSOR, RoadStatus.BLOCKED),
        ]
        with pytest.raises(ValueError) as exc_info:
            infer_road_status(reports, cpt)
        msg = str(exc_info.value)
        assert "posterior is zero for all statuses" in msg
        # Context must be rich enough to debug from the message alone.
        assert "'A'" in msg and "'B'" in msg
        assert "Clear" in msg
        assert "Citizen" in msg and "Blocked" in msg