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

from src.domain.entities import Incident, Responder
from src.planning.routing import Route, Router
from src.planning.travel_time import EdgeCostModel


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


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def responder_position(
    responder: Responder, chain: Sequence[Assignment]
) -> str:
    """Where the responder departs from for the next assignment.

    * Empty chain → ``responder.start_location``.
    * Non-empty   → the last node of the previous assignment's route
      (i.e. the location of the previously handled incident).
    """
    if not chain:
        return responder.start_location
    return chain[-1].route.path[-1]


def responder_ready_time(
    responder: Responder, chain: Sequence[Assignment]
) -> float:
    """Earliest simulation time at which the responder can depart.

    * Empty chain → ``max(time_until_available, 0.0)`` (entity validation
      already rejects negatives, so the ``max`` is purely defensive).
    * Non-empty   → the previous assignment's ``busy_until``.
    """
    if not chain:
        return max(responder.time_until_available, 0.0)
    return chain[-1].busy_until


# ---------------------------------------------------------------------------
# Core primitive
# ---------------------------------------------------------------------------

def compute_transit(
    responder: Responder,
    chain: Sequence[Assignment],
    incident: Incident,
    router: Router,
    cost: EdgeCostModel,
    *,
    now: float = 0.0,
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

    Returns
    -------
    Assignment
        A feasible chain extension, with concrete start / arrival /
        busy-until times.
    None
        If no route exists from the responder's position to the incident
        (either the graph is disconnected or every path is impassable).
    """
    position = responder_position(responder, chain)
    ready = responder_ready_time(responder, chain)

    route = router.route(position, incident.location, cost)
    if route is None:
        return None

    start_time = max(ready, incident.timestamp, now)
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