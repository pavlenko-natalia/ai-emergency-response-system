"""Learning-driven repositioning policy.

At each policy tick the trained demand model forecasts the next-window
incident count per district and skill.  An idle responder is sent to the
staging node of the district with the highest forecast for the skills it
actually holds, provided that

* the destination is meaningfully better than staying put,
* the move is short enough to preserve responsiveness,
* the responder is on duty and has no planned assignment.

Every proposal is re-validated by the engine; the policy is advisory.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.domain.entities import Responder
from src.learning.geography import (
    Geography,
    district_for_node,
    staging_node_for,
)
from src.learning.model import DemandModel
from src.planning.repositioning import (
    Repositioning,
    RepositioningContext,
)
from src.planning.routing import Route
from src.planning.schedule import Activity, responder_position

# Defaults are the configuration selected on the 24 validation days
# (see experiments/repositioning_validation.md).  They are not tuned on the
# held-out evaluation split.
DEFAULT_POLICY_TICK_S = 300.0
DEFAULT_MAX_MOVE_DURATION_S = 600.0
DEFAULT_MOVE_COOLDOWN_S = 1_800.0
DEFAULT_MIN_EXPECTED = 0.75
DEFAULT_MIN_GAIN = 0.5
DEFAULT_MIN_TOTAL_EXPECTED = 2.0


@dataclass(frozen=True)
class ForecastPolicyConfig:
    max_move_duration_s: float = DEFAULT_MAX_MOVE_DURATION_S
    move_cooldown_s: float = DEFAULT_MOVE_COOLDOWN_S
    min_expected: float = DEFAULT_MIN_EXPECTED
    min_gain: float = DEFAULT_MIN_GAIN
    min_total_expected: float = DEFAULT_MIN_TOTAL_EXPECTED
    travel_cost_weight: float = 0.002
    inbound_cap: bool = True

    def __post_init__(self) -> None:
        for name in (
            "max_move_duration_s", "move_cooldown_s",
            "min_expected", "min_gain", "min_total_expected",
            "travel_cost_weight",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "max_move_duration_s": self.max_move_duration_s,
            "move_cooldown_s": self.move_cooldown_s,
            "min_expected": self.min_expected,
            "min_gain": self.min_gain,
            "min_total_expected": self.min_total_expected,
            "travel_cost_weight": self.travel_cost_weight,
            "inbound_cap": self.inbound_cap,
        }


class ForecastRepositioningPolicy:
    """Move idle responders toward predicted demand hotspots."""

    def __init__(
        self,
        model: DemandModel,
        geography: Geography,
        config: ForecastPolicyConfig | None = None,
    ) -> None:
        self._model = model
        self._geography = geography
        self._config = config or ForecastPolicyConfig()
        self._next_eligible: dict[str, float] = {}
        self._inbound: dict[int, list[float]] = {}
        self._route_cache: dict[tuple[str, str], Route | None] = {}
        self._cache_now: float | None = None
        self._cache: dict[int, dict[str, float]] | None = None

    @property
    def config(self) -> ForecastPolicyConfig:
        return self._config

    def invalidate_cache(self) -> None:
        self._cache_now = None
        self._cache = None

    def propose(
        self,
        context: RepositioningContext,
        responder: Responder,
        chain: Sequence[Activity],
    ) -> Repositioning | None:
        now = context.now
        last = self._next_eligible.get(responder.responder_id)
        if last is not None and now + 1e-9 < last:
            return None

        position = responder_position(responder, chain)
        try:
            current_district = district_for_node(self._geography, position)
        except ValueError:
            return None

        forecast = self._forecast(now, context)
        if forecast is None:
            return None

        total_expected = sum(
            value for skills in forecast.values() for value in skills.values()
        )
        if total_expected < self._config.min_total_expected:
            return None

        scores = {
            district: sum(
                forecast.get(district, {}).get(skill, 0.0)
                for skill in responder.capabilities
            )
            for district in forecast
        }
        if not scores:
            return None
        current_score = scores.get(current_district, 0.0)

        candidates: list[tuple[float, float, int, Route, float]] = []
        for district in sorted(scores):
            if district == current_district:
                continue
            score = scores[district]
            if score < self._config.min_expected:
                continue
            target_node = staging_node_for(self._geography, district)
            if target_node == position:
                continue
            route = self._cached_route(position, target_node, context)
            if route is None or not route.path:
                continue
            if route.total_time <= 0.0:
                continue
            if route.total_time > self._config.max_move_duration_s:
                continue
            arrival = now + route.total_time
            if arrival > context.horizon + 1e-9:
                continue
            if responder.shift_intervals:
                interval = next(
                    (s for s in responder.shift_intervals if s.contains(now)),
                    None,
                )
                if interval is None or arrival > interval.end + 1e-9:
                    continue
            utility = (
                score - self._config.travel_cost_weight * route.total_time
            )
            candidates.append((utility, score, district, route, arrival))

        if not candidates:
            return None
        utility, best_score, best_district, route, arrival = max(
            candidates, key=lambda c: (c[0], c[1], -c[2])
        )
        if utility < current_score + self._config.min_gain:
            return None

        if self._config.inbound_cap:
            self._prune_inbound(now)
            capacity = max(
                1, math.ceil(sum(forecast.get(best_district, {}).values()))
            )
            if len(self._inbound.get(best_district, [])) >= capacity:
                return None

        self._next_eligible[responder.responder_id] = (
            arrival + self._config.move_cooldown_s
        )
        self._inbound.setdefault(best_district, []).append(arrival)
        return Repositioning(
            responder_id=responder.responder_id,
            target_node=route.path[-1],
            district=best_district,
            route=route,
            start_time=now,
            arrival_time=arrival,
            reason="forecast",
            predicted_value=best_score,
        )

    def _cached_route(self, position: str, target: str, context) -> Route | None:
        key = (position, target)
        if key not in self._route_cache:
            self._route_cache[key] = context.router.route(
                position, target, context.cost
            )
        return self._route_cache[key]

    def _prune_inbound(self, now: float) -> None:
        for district, arrivals in list(self._inbound.items()):
            remaining = [t for t in arrivals if t > now + 1e-9]
            if remaining:
                self._inbound[district] = remaining
            else:
                del self._inbound[district]

    def _forecast(
        self, now: float, context: RepositioningContext
    ) -> dict[int, dict[str, float]] | None:
        if self._cache_now is not None and abs(now - self._cache_now) < 1e-9:
            return self._cache
        try:
            values = self._model.forecast_by_district(
                now,
                context.known_incidents,
                context.scenario,
                self._geography,
            )
        except (ValueError, KeyError):
            return None
        self._cache_now = now
        self._cache = values
        return values
