"""Learning-driven repositioning policy tests (fake forecasts, no training)."""
from __future__ import annotations

import dataclasses

from src.domain.entities import ShiftInterval
from src.learning.geography import build_geography
from src.learning.policy import (
    ForecastPolicyConfig,
    ForecastRepositioningPolicy,
)
from src.planning.repositioning import RepositioningContext
from src.planning.routing import UcsRouter
from src.planning.travel_time import EdgeCostModel
from src.domain.entities import RoadStatus, TrafficState

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}

_HOT_DISTRICT = 4


class _FakeModel:
    def __init__(self, values: dict[int, dict[str, float]]) -> None:
        self._values = values
        self.calls = 0

    def forecast_by_district(self, now, incidents, scenario, geography):
        self.calls += 1
        return {district: dict(skills) for district, skills in self._values.items()}


def _values(best: float = 2.0) -> dict[int, dict[str, float]]:
    return {
        district: {"A": 0.2 if district != _HOT_DISTRICT else best, "B": 0.0}
        for district in range(6)
    }


def _context(scenario, now: float = 0.0):
    graph = scenario.graph
    cost = EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )
    return RepositioningContext(
        now=now,
        horizon=43_200.0,
        known_incidents=(),
        current_plan=(),
        chains={r.responder_id: () for r in scenario.responders},
        repositionings=(),
        scenario=scenario,
        cost=cost,
        router=UcsRouter(graph),
    )


def _policy(model, geography, **overrides):
    config = ForecastPolicyConfig(**overrides)
    return ForecastRepositioningPolicy(model, geography, config)


def test_policy_moves_to_hotspot_staging_node(
    synthetic_city, synthetic_geography
) -> None:
    model = _FakeModel(_values())
    policy = _policy(model, synthetic_geography)
    responder = synthetic_city.responders[0]
    move = policy.propose(_context(synthetic_city), responder, [])
    assert move is not None
    assert move.responder_id == responder.responder_id
    assert move.district == _HOT_DISTRICT
    assert move.target_node == synthetic_geography.districts[_HOT_DISTRICT].staging_node
    assert move.route.path[0] == responder.start_location
    assert move.start_time == 0.0
    assert move.arrival_time == move.route.total_time
    assert move.reason == "forecast"


def test_policy_respects_cooldown(
    synthetic_city, synthetic_geography
) -> None:
    model = _FakeModel(_values())
    policy = _policy(model, synthetic_geography, move_cooldown_s=900.0)
    responder = synthetic_city.responders[0]
    assert policy.propose(_context(synthetic_city), responder, []) is not None
    assert policy.propose(_context(synthetic_city, now=100.0), responder, []) is None
    # Arrival is at 200 s, so the next move is allowed at 1100 s.
    assert policy.propose(_context(synthetic_city, now=1_099.0), responder, []) is None
    assert policy.propose(_context(synthetic_city, now=1_100.0), responder, []) is not None


def test_policy_inbound_cap_prevents_herding(two_responder_city) -> None:
    scenario = two_responder_city
    geography = build_geography(scenario.nodes)
    values = {d: {"A": 0.2, "B": 0.0} for d in range(6)}
    values[_HOT_DISTRICT]["A"] = 1.0
    policy = _policy(_FakeModel(values), geography, min_gain=0.25)
    context = _context(scenario)
    assert policy.propose(context, scenario.responders[0], []) is not None
    # Capacity is ceil(1.0) = 1, so the second responder stays put.
    assert policy.propose(context, scenario.responders[1], []) is None


def test_policy_travel_cost_can_keep_responder(
    synthetic_city, synthetic_geography
) -> None:
    policy = _policy(
        _FakeModel(_values()), synthetic_geography, travel_cost_weight=0.01
    )
    responder = synthetic_city.responders[0]
    assert policy.propose(_context(synthetic_city), responder, []) is None


def test_policy_stays_when_demand_is_quiet(
    synthetic_city, synthetic_geography
) -> None:
    model = _FakeModel({d: {"A": 0.05, "B": 0.0} for d in range(6)})
    policy = _policy(model, synthetic_geography)
    responder = synthetic_city.responders[0]
    assert policy.propose(_context(synthetic_city), responder, []) is None


def test_policy_stays_when_best_district_is_current(
    synthetic_city, synthetic_geography
) -> None:
    values = {d: {"A": 0.2, "B": 0.0} for d in range(6)}
    values[0]["A"] = 3.0
    policy = _policy(_FakeModel(values), synthetic_geography)
    responder = synthetic_city.responders[0]
    assert policy.propose(_context(synthetic_city), responder, []) is None


def test_policy_rejects_long_move(
    synthetic_city, synthetic_geography
) -> None:
    policy = _policy(
        _FakeModel(_values()), synthetic_geography, max_move_duration_s=50.0
    )
    responder = synthetic_city.responders[0]
    assert policy.propose(_context(synthetic_city), responder, []) is None


def test_policy_requires_on_duty_responder(
    synthetic_city, synthetic_geography
) -> None:
    responder = dataclasses.replace(
        synthetic_city.responders[0],
        shift_intervals=(ShiftInterval(1_000.0, 2_000.0),),
    )
    scenario = dataclasses.replace(
        synthetic_city, responders=[responder]
    )
    policy = _policy(_FakeModel(_values()), synthetic_geography)
    assert policy.propose(_context(scenario), responder, []) is None
    assert policy.propose(_context(scenario, now=1_000.0), responder, []) is not None


def test_policy_caches_forecast_within_tick(two_responder_city) -> None:
    scenario = two_responder_city
    geography = build_geography(scenario.nodes)
    model = _FakeModel(_values())
    policy = _policy(model, geography)
    context = _context(scenario)
    first = policy.propose(context, scenario.responders[0], [])
    second = policy.propose(context, scenario.responders[1], [])
    assert first is not None and second is not None
    assert model.calls == 1


def test_default_config_matches_validation_selection() -> None:
    config = ForecastPolicyConfig()
    assert config.move_cooldown_s == 1_800.0
    assert config.min_expected == 0.75
    assert config.min_gain == 0.5
    assert config.min_total_expected == 2.0
    assert config.travel_cost_weight == 0.002
    assert config.inbound_cap is True
