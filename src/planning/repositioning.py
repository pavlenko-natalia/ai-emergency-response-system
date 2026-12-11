"""Repositioning activities (A2).

A repositioning move sends an idle responder to a public staging node in a
predicted hotspot.  It is **not** an incident assignment: ``plan.json`` stays
assignment-only, while moves are audited in ``repositioning.json`` and in the
timeline.  A move is a first-class activity in the responder's chain so the
next incident route starts from the staging node after arrival.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from src.config import TIME_EPSILON
from src.domain.entities import Incident, Responder
from src.domain.scenario import Scenario
from src.planning.routing import Route, Router
from src.planning.schedule import Activity, Assignment
from src.planning.travel_time import EdgeCostModel

DISTRICT_COUNT = 6


@dataclass(frozen=True)
class Repositioning:
    """One committed idle move to a staging node.

    ``reason`` and ``predicted_value`` are audit fields produced by the
    policy; the engine never uses them for feasibility decisions.
    """

    responder_id: str
    target_node: str
    district: int
    route: Route
    start_time: float
    arrival_time: float
    reason: str = "forecast"
    predicted_value: float = 0.0

    def __post_init__(self) -> None:
        if not self.route.path:
            raise ValueError("Repositioning.route.path must not be empty")
        if self.route.path[-1] != self.target_node:
            raise ValueError(
                f"Repositioning.route ends at {self.route.path[-1]!r}, "
                f"target_node is {self.target_node!r}"
            )
        if self.start_time < -TIME_EPSILON:
            raise ValueError(
                f"Repositioning.start_time must be >= 0, "
                f"got {self.start_time!r}"
            )
        expected = self.start_time + self.route.total_time
        if abs(self.arrival_time - expected) > (
            TIME_EPSILON * max(1.0, abs(expected))
        ):
            raise ValueError(
                f"Repositioning.arrival_time={self.arrival_time!r} does not "
                f"equal start_time + route.total_time={expected!r}"
            )
        if not (0 <= self.district < DISTRICT_COUNT):
            raise ValueError(
                f"Repositioning.district must be in [0, {DISTRICT_COUNT}), "
                f"got {self.district!r}"
            )
        if not math.isfinite(self.predicted_value):
            raise ValueError(
                "Repositioning.predicted_value must be finite, "
                f"got {self.predicted_value!r}"
            )

    @property
    def end_time(self) -> float:
        """When the responder becomes free at the staging node."""
        return self.arrival_time


@dataclass(frozen=True)
class RepositioningContext:
    """Read-only snapshot handed to a repositioning policy.

    The context contains only public information and incidents already
    released by the feed.  It never exposes generator internals or future
    rows.
    """

    now: float
    horizon: float
    known_incidents: Sequence[Incident]
    current_plan: Sequence[Assignment]
    chains: Mapping[str, Sequence[Activity]]
    repositionings: Sequence[Repositioning]
    scenario: Scenario
    cost: EdgeCostModel
    router: Router


@runtime_checkable
class RepositioningPolicy(Protocol):
    """A policy that may propose one idle move for one responder.

    Returning ``None`` means "stay put".  The engine independently validates
    every proposal before committing it.
    """

    def propose(
        self,
        context: RepositioningContext,
        responder: Responder,
        chain: Sequence[Activity],
    ) -> Repositioning | None: ...
