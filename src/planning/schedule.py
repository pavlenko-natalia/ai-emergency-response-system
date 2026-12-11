"""Chain-aware transit primitive: given a responder, an existing chain of
assignments, and a new incident, compute the concrete :class:`Assignment`.

Used by Stage 9's CSP allocator to test feasibility of placing an incident
on a responder's chain. Computes start / arrival / busy-until times and
returns the corresponding route.

Semantics
---------
* **`start_time = max(ready_time, incident.timestamp, now)`** —
  the responder cannot start an assignment before:
    1. it becomes free (``ready_time``),
    2. the incident is known (``incident.timestamp``),
    3. the current simulation time (``now``, optional, defaults to 0).

  The first two conditions are physical reality; the third makes online
  planning safe: an incident revealed at t=100 but replanned at t=500 starts
  at t=500, not t=100.

* **No deadline check here.** Whether ``arrival_time <= deadline`` is a soft
  constraint handled by the allocator (Stage 9) via the objective. This
  function only returns a *feasible* assignment; it does not judge quality.

* **No return-to-base.** After handling an incident, the responder stays at
  that incident's location until the next assignment (the plan's recommended
  simplification; documented as a limitation).

* **No type/capability check here.** Stage 9 is responsible for ensuring the
  responder has the required capability; ``compute_transit`` trusts its
  inputs.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from src.config import TIME_EPSILON
from src.domain.entities import Incident, Responder
from src.planning.routing import Route, Router
from src.planning.travel_time import EdgeCostModel


@runtime_checkable
class Activity(Protocol):
    """A scheduled responder activity: incident work or a repositioning move."""

    route: Route
    start_time: float

    @property
    def end_time(self) -> float: ...


@dataclass(frozen=True)
class Assignment:
    """One responder→incident dispatch.

    Fields
    ------
    responder_id, incident_id
        Identifiers; string keys into the scenario.
    route
        The chosen path through the graph (see :class:`Route`).
    start_time
        Simulation time at which the responder departs (seconds).
    arrival_time
        ``start_time + route.total_time`` — when the responder reaches the
        incident location (seconds).
    busy_until
        ``arrival_time + incident.time_required`` — when the responder is
        free again (seconds). Stored explicitly so chain construction and
        plan validation need no incident lookup.
    """

    responder_id: str
    incident_id: str
    route: Route
    start_time: float
    arrival_time: float
    busy_until: float

    @property
    def end_time(self) -> float:
        """When the responder becomes free again."""
        return self.busy_until


# ---------------------------------------------------------------------------
# Shift-aware departure time
# ---------------------------------------------------------------------------

def earliest_on_duty_start(
    responder: Responder,
    earliest: float,
    duration: float,
    *,
    require_completion: bool = False,
) -> float | None:
    """Return the earliest duty-compliant start time, or ``None``.

    Parameters
    ----------
    responder
        Responder whose ``shift_intervals`` are consulted.  An empty tuple
        means legacy unrestricted duty, so ``earliest`` is returned.
    earliest
        Earliest physically possible departure (after availability, the
        incident timestamp, and the current simulation clock).
    duration
        How long the responder must remain occupied from ``start`` onward
        (route time plus on-scene work for an incident).
    require_completion
        When true, the whole busy interval must fit inside one shift.
        When false (the A2 default), only the *start* must be on duty; work
        may overrun ``shift_end``.

    Returns
    -------
    float | None
        ``None`` when no current or future shift can accommodate the work.
    """
    if duration < 0.0:
        raise ValueError(f"duration must be >= 0, got {duration!r}")

    intervals = responder.shift_intervals
    if not intervals:
        return earliest

    if require_completion:
        for interval in intervals:
            start = max(earliest, interval.start)
            if start >= interval.end:
                continue
            if start + duration <= interval.end + TIME_EPSILON:
                return start
        return None

    for interval in intervals:
        if interval.end <= earliest:
            continue
        return max(earliest, interval.start)
    return None


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def responder_position(
    responder: Responder, chain: Sequence[Activity]
) -> str:
    """Where the responder departs from for the next activity.

    * Empty chain → ``responder.start_location``.
    * Non-empty   → the last destination of the previous activity's route
      (an incident location or a staging node).
    """
    if not chain:
        return responder.start_location
    return chain[-1].route.path[-1]


def responder_ready_time(
    responder: Responder, chain: Sequence[Activity]
) -> float:
    """Earliest simulation time at which the responder can depart.

    * Empty chain → ``max(time_until_available, 0.0)`` (entity validation
      already rejects negatives, so the ``max`` is purely defensive).
    * Non-empty   → the previous activity's ``end_time``.
    """
    if not chain:
        return max(responder.time_until_available, 0.0)
    return chain[-1].end_time


# ---------------------------------------------------------------------------
# Core primitive
# ---------------------------------------------------------------------------

def compute_transit(
    responder: Responder,
    chain: Sequence[Activity],
    incident: Incident,
    router: Router,
    cost: EdgeCostModel,
    *,
    now: float = 0.0,
    require_shift_completion: bool = False,
) -> Assignment | None:
    """Compute the next assignment of ``incident`` to ``responder``.

    Parameters
    ----------
    responder
        The responder being chained.
    chain
        Previously accepted assignments for this responder (in chronological
        order). Empty for the first assignment.
    incident
        The candidate incident.
    router
        The routing strategy (UCS or A*).
    cost
        The edge-cost model used by ``router``.
    now
        Current simulation time. Defaults to ``0.0``; Stage 12 passes the
        actual simulation clock so already-known incidents cannot be
        scheduled to start in the past.
    require_shift_completion
        When true, the whole assignment must finish inside one duty window.
        The A2 default is false: the assignment must *start* on duty, but
        work may continue after ``shift_end``.

    Returns
    -------
    Assignment
        A feasible chain extension, with concrete start / arrival /
        busy-until times.
    None
        If no route exists from the responder's position to the incident,
        or no duty window can accept the start.
    """
    position = responder_position(responder, chain)
    ready = responder_ready_time(responder, chain)

    route = router.route(position, incident.location, cost)
    if route is None:
        return None

    candidate = max(ready, incident.timestamp, now)
    start_time = earliest_on_duty_start(
        responder,
        candidate,
        route.total_time + incident.time_required,
        require_completion=require_shift_completion,
    )
    if start_time is None:
        return None

    arrival_time = start_time + route.total_time
    busy_until = arrival_time + incident.time_required

    return Assignment(
        responder_id=responder.responder_id,
        incident_id=incident.incident_id,
        route=route,
        start_time=start_time,
        arrival_time=arrival_time,
        busy_until=busy_until,
    )