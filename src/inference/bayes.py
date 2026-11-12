"""Bayesian inference of true road status from weather + noisy reports.

Model
-----
For a single directed edge with weather ``w`` and reports ``r_1..r_n``:

    P(S = s | w, r_1..r_n)
      ∝ P(S = s | w) · Π_i P(r_i | S = s)

with:
  * ``P(S | w)`` from ``road_status_given_weather[w]``,
  * ``P(r_i | S = s)`` from the source's reliability table
    (``citizen_report`` / ``police_report`` / ``sensor_report``),
  * **conditional independence** of reports given ``S``. Reports from the
    *same* source are also treated as independent (a documented limitation,
    not a bug — see the report).

Computation is done in log-space to avoid underflow when many reports
accumulate (500+ identical reports would otherwise collapse to 0.0).

Weather aggregation
-------------------
Each report carries a ``weather`` field. When reports on the same edge
disagree, we pick the majority weather and log a warning; ties fall back to
the marginal prior ``Σ_w P(w) · P(S | w)``. The rule is deliberately
conservative: no evidence is discarded, but the prior cannot be confidently
determined in a tie.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Sequence

from src.domain.entities import (
    ReportSource,
    RoadReport,
    RoadStatus,
    Weather,
)
from src.domain.scenario import RoadProbabilityTables, Scenario

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Log-space helpers
# ---------------------------------------------------------------------------

def _safe_log(p: float) -> float:
    """``math.log`` that maps ``p <= 0`` to ``-inf`` instead of raising."""
    if p <= 0.0:
        return float("-inf")
    return math.log(p)


def _normalise(
    log_posterior: dict[RoadStatus, float],
    *,
    context: str = "",
) -> dict[RoadStatus, float]:
    """Turn unnormalised log-posteriors into a probability distribution.

    Raises ``ValueError`` when every log-posterior is ``-inf`` (evidence is
    impossible under every hypothesis). ``context`` (typically edge, weather,
    and the list of reports) is appended to the message so the caller does not
    need to re-run to see what was fed in.
    """
    m = max(log_posterior.values())
    if m == float("-inf"):
        suffix = f" [{context}]" if context else ""
        raise ValueError(
            "posterior is zero for all statuses — evidence is impossible "
            f"under every hypothesis{suffix}"
        )
    post = {s: math.exp(lp - m) for s, lp in log_posterior.items()}
    total = sum(post.values())
    return {s: p / total for s, p in post.items()}


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def status_prior(
    weather: Weather | None,
    cpt: RoadProbabilityTables,
) -> dict[RoadStatus, float]:
    """Return P(RoadStatus), conditioned on weather when given, else marginal.

    * ``weather`` is ``Weather`` → direct lookup ``P(S | weather)``.
    * ``weather`` is ``None``     → marginalise ``Σ_w P(w) · P(S | w)``.
    """
    if weather is not None:
        row = cpt.status_given_weather[weather]
        return {s: row[s] for s in RoadStatus}
    marginal: dict[RoadStatus, float] = {s: 0.0 for s in RoadStatus}
    for w in Weather:
        w_p = cpt.weather_prior[w]
        if w_p == 0.0:
            continue
        row = cpt.status_given_weather[w]
        for s in RoadStatus:
            marginal[s] += w_p * row[s]
    return marginal


# ---------------------------------------------------------------------------
# Weather aggregation
# ---------------------------------------------------------------------------

def _aggregate_weather(reports: Sequence[RoadReport]) -> Weather | None:
    """Pick a single weather to condition the prior on.

    Rules (in order):

    1. No reports                     → ``None`` (caller uses marginal prior).
    2. All reports agree on weather   → that weather.
    3. Clear majority                 → majority weather (``logger.info``).
    4. Tie                            → ``None`` (marginal prior; ``logger.warning``).

    The tie rule is statistically sound: with conflicting weather
    information of equal weight, the marginal prior is the only defensible
    choice. The report evidence is still applied afterwards, so the
    posterior is not just the marginal.
    """
    if not reports:
        return None
    counts = Counter(r.weather for r in reports)
    if len(counts) == 1:
        return next(iter(counts))

    ordered = counts.most_common()
    edge = (reports[0].src, reports[0].dst)
    if len(ordered) >= 2 and ordered[0][1] == ordered[1][1]:
        logger.warning(
            "weather tie on edge %r: %s; falling back to marginal prior",
            edge,
            {w.value: c for w, c in counts.items()},
        )
        return None

    top_weather, _ = ordered[0]
    logger.info(
        "weather disagreement on edge %r: %s; using majority %r",
        edge,
        {w.value: c for w, c in counts.items()},
        top_weather.value,
    )
    return top_weather


# ---------------------------------------------------------------------------
# Per-edge inference
# ---------------------------------------------------------------------------

_REPORT_TABLE_GETTER = {
    ReportSource.CITIZEN: lambda cpt: cpt.citizen,
    ReportSource.POLICE: lambda cpt: cpt.police,
    ReportSource.SENSOR: lambda cpt: cpt.sensor,
}


def infer_road_status(
    reports: Sequence[RoadReport],
    cpt: RoadProbabilityTables,
) -> dict[RoadStatus, float]:
    if reports:
        first_edge = (reports[0].src, reports[0].dst)
        for r in reports:
            if (r.src, r.dst) != first_edge:
                raise ValueError(
                    f"infer_road_status: reports span multiple edges "
                    f"({first_edge} and {(r.src, r.dst)})"
                )

    weather = _aggregate_weather(reports)
    prior = status_prior(weather, cpt)

    log_lik: dict[RoadStatus, float] = {s: 0.0 for s in RoadStatus}
    for report in reports:
        table = _REPORT_TABLE_GETTER[report.source](cpt)
        for s in RoadStatus:
            log_lik[s] += _safe_log(table[s][report.reported_status])

    log_posterior = {s: _safe_log(prior[s]) + log_lik[s] for s in RoadStatus}

    if reports:
        context = (
            f"edge=({reports[0].src!r}, {reports[0].dst!r}), "
            f"weather={weather.value if weather else 'None'}, "
            f"reports={[(r.source.value, r.reported_status.value) for r in reports]}"
        )
    else:
        context = "no reports"

    return _normalise(log_posterior, context=context)


# ---------------------------------------------------------------------------
# Whole-scenario inference
# ---------------------------------------------------------------------------

def infer_all_roads(
    scenario: Scenario,
) -> dict[tuple[str, str], dict[RoadStatus, float]]:
    """Infer road status for every directed edge that has usable reports.

    Edges with no reports are omitted — Stage 6's :class:`EdgeCostModel`
    is expected to fall back to :func:`status_prior` in that case.

    Reports on edges that do not exist in ``scenario.graph`` are silently
    skipped (``build_scenario`` already warned about them; this function
    logs at DEBUG for traceability). Downstream consumers never look up
    a status for a non-existent edge, so no information is lost.
    """
    grouped: dict[tuple[str, str], list[RoadReport]] = {}
    unknown_edges: set[tuple[str, str]] = set()
    for report in scenario.road_reports:
        edge = (report.src, report.dst)
        if scenario.graph.road(*edge) is None:
            unknown_edges.add(edge)
            continue
        grouped.setdefault(edge, []).append(report)

    if unknown_edges:
        logger.debug(
            "infer_all_roads: skipped reports on %d unknown edges: %s",
            len(unknown_edges),
            sorted(unknown_edges),
        )

    return {
        edge: infer_road_status(reports, scenario.road_cpt)
        for edge, reports in grouped.items()
    }