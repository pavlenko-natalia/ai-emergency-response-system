"""Composite scenario types: the full parsed state of one evaluation scenario.

These are frozen dataclasses so callers cannot swap fields by mistake, but
the *containers* (lists / dicts) are not deeply immutable — treat them as
read-only by convention. Deep freezing would force every consumer to work
with tuples and Mapping views, which complicates the algorithms downstream
without buying real safety (nothing in the codebase mutates them).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.domain.entities import (
    Incident,
    Node,
    Responder,
    Road,
    RoadReport,
    RoadStatus,
    TrafficState,
    Weather,
)
from src.domain.graph import Graph

@dataclass(frozen=True)
class RoadProbabilityTables:
    """Bayesian CPTs used to infer true road status from weather + reports.

    * ``weather_prior[w]`` = P(Weather = w)
    * ``status_given_weather[w][s]`` = P(RoadStatus = s | Weather = w)
    * ``citizen[true][reported]`` = P(report = reported | status = true)
      (analogously for ``police`` and ``sensor``)
    """

    weather_prior: dict[Weather, float]
    status_given_weather: dict[Weather, dict[RoadStatus, float]]
    citizen: dict[RoadStatus, dict[RoadStatus, float]]
    police: dict[RoadStatus, dict[RoadStatus, float]]
    sensor: dict[RoadStatus, dict[RoadStatus, float]]


@dataclass(frozen=True)
class HMMParameters:
    """Discrete-emission HMM parameters over ``TrafficState``.

    * ``initial[s]`` = P(X_1 = s)
    * ``transition[s][s']`` = P(X_{t+1} = s' | X_t = s)
    * ``emission[s][o]`` = P(O_t = o | X_t = s)
    """

    initial: dict[TrafficState, float]
    transition: dict[TrafficState, dict[TrafficState, float]]
    emission: dict[TrafficState, dict[TrafficState, float]]


@dataclass(frozen=True)
class Scenario:
    """Everything one scenario provides, parsed into typed entities.

    ``observed_traffic`` keys are directed ``(from, to)`` pairs. Each value
    is the *chronological* HMM sequence for that directed edge, sorted by the
    CSV's ``observation_nr`` — which is a sequence index, **not** a timestamp.
    Roads with no observations are simply absent (callers fall back to the
    HMM stationary distribution in Stage 6).

    ``graph`` is the directed graph built from ``nodes`` and ``roads``; it is
    populated by :func:`src.io.loader.load_scenario` and validated by
    :func:`src.io.loader.build_scenario`.
    """

    nodes: list[Node]
    roads: list[Road]
    responders: list[Responder]
    incidents: list[Incident]
    road_reports: list[RoadReport]
    observed_traffic: dict[tuple[str, str], list[TrafficState]]
    road_cpt: RoadProbabilityTables
    hmm: HMMParameters
    graph: Graph