"""Independent plan validator.

Re-derives every hard constraint on a ``list[Assignment]`` from the scenario
and the cost model — it does **not** trust the allocator's internal state.
This lets it catch allocator bugs, engine bugs (Stage 12), and serialisation
bugs (Stage 13) that the allocator itself cannot see.

Deadline misses are **soft** and are returned by a separate function
(:func:`deadline_violations`); they never block plan validity.

The :func:`validate_plan` orchestrator delegates to focused helpers, one per
constraint family, so the checks are individually readable and each helper
has a single reason to change. Output order (violation kinds, indices, and
messages) is preserved exactly.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.domain.entities import Incident, Responder
from src.domain.scenario import Scenario
from src.planning.schedule import Assignment
from src.planning.travel_time import EdgeCostModel
from src.config import TIME_EPSILON


@dataclass(frozen=True)
class Violation:
    """One problem found in a plan.

    ``assignment_idx`` is the index into the input plan (``-1`` for
    hypothetical plan-level problems that don't belong to a single row).
    """

    kind: str
    assignment_idx: int
    detail: str


# ---------------------------------------------------------------------------
# Hard constraints — orchestrator
# ---------------------------------------------------------------------------

def validate_plan(
    plan: Sequence[Assignment],
    scenario: Scenario,
    cost: EdgeCostModel,
) -> list[Violation]:
    """Return every hard-constraint violation in ``plan`` (empty if valid).

    Each helper below implements one constraint family; the orchestrator
    fixes the order of the sweep so violation output is deterministic.

    Checked per assignment:
      * ``responder_id`` / ``incident_id`` exist in the scenario,
      * the incident appears at most once in the plan,
      * non-negative ``start_time``; arrival / busy-until in order,
      * route path is non-empty, edge-connected, and every edge is passable
        under the *current* cost model,
      * ``route.total_time`` / ``total_distance`` match the recomputed values,
      * ``arrival_time == start_time + route.total_time``,
      * ``busy_until == arrival_time + incident.time_required``,
      * responder has the required capability,
      * ``start_time >= incident.timestamp`` (online planning),
      * route ends at ``incident.location``.

    Checked per responder:
      * first assignment starts at ``responder.start_location``,
      * first assignment starts at or after ``responder.time_until_available``,
      * each subsequent route starts where the previous one ended,
      * no two assignments overlap in the busy interval ``[start, busy_until]``.
    """
    violations: list[Violation] = []

    responders_by_id = {r.responder_id: r for r in scenario.responders}
    incidents_by_id = {i.incident_id: i for i in scenario.incidents}

    by_responder = _build_by_responder(plan, responders_by_id)
    _check_duplicate_incidents(plan, violations)

    for idx, a in enumerate(plan):
        responder = responders_by_id.get(a.responder_id)
        incident = incidents_by_id.get(a.incident_id)

        _check_assignment_references(idx, a, responder, incident, violations)
        _check_time_ordering(idx, a, violations)
        _check_route(idx, a, scenario, cost, incident, violations)
        _check_arrival_and_busy(idx, a, incident, violations)
        _check_capability(idx, a, responder, incident, violations)
        _check_online_planning(idx, a, incident, violations)

    _check_responder_chains(by_responder, responders_by_id, violations)

    return violations


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def _build_by_responder(
    plan: Sequence[Assignment],
    responders_by_id: dict[str, Responder],
) -> dict[str, list[tuple[int, Assignment]]]:
    """Group assignments by known responder, preserving plan order.

    Assignments whose responder is unknown are intentionally excluded from
    the chain check — they are flagged by :func:`_check_assignment_references`
    and have no chain to validate.
    """
    by_responder: dict[str, list[tuple[int, Assignment]]] = {}
    for idx, a in enumerate(plan):
        if a.responder_id in responders_by_id:
            by_responder.setdefault(a.responder_id, []).append((idx, a))
    return by_responder


# ---------------------------------------------------------------------------
# Plan-wide checks
# ---------------------------------------------------------------------------

def _check_duplicate_incidents(
    plan: Sequence[Assignment],
    violations: list[Violation],
) -> None:
    """Emit ``duplicate_incident`` for any incident assigned twice."""
    seen: dict[str, int] = {}
    for idx, a in enumerate(plan):
        if a.incident_id in seen:
            violations.append(Violation(
                "duplicate_incident", idx,
                f"incident {a.incident_id!r} already assigned at "
                f"index {seen[a.incident_id]}",
            ))
        else:
            seen[a.incident_id] = idx


# ---------------------------------------------------------------------------
# Per-assignment checks
# ---------------------------------------------------------------------------

def _check_assignment_references(
    idx: int,
    a: Assignment,
    responder: Responder | None,
    incident: Incident | None,
    violations: list[Violation],
) -> None:
    """Flag responder / incident IDs that do not exist in the scenario."""
    if responder is None:
        violations.append(Violation(
            "unknown_responder", idx,
            f"responder {a.responder_id!r} not in scenario",
        ))
    if incident is None:
        violations.append(Violation(
            "unknown_incident", idx,
            f"incident {a.incident_id!r} not in scenario",
        ))


def _check_time_ordering(
    idx: int,
    a: Assignment,
    violations: list[Violation],
) -> None:
    """Enforce ``start_time <= arrival_time <= busy_until`` and non-negative start."""
    if a.start_time < -TIME_EPSILON:
        violations.append(Violation(
            "negative_start_time", idx, f"start_time={a.start_time!r}",
        ))
    if a.arrival_time + TIME_EPSILON < a.start_time:
        violations.append(Violation(
            "arrival_before_start", idx,
            f"start={a.start_time!r}, arrival={a.arrival_time!r}",
        ))
    if a.busy_until + TIME_EPSILON < a.arrival_time:
        violations.append(Violation(
            "busy_until_before_arrival", idx,
            f"arrival={a.arrival_time!r}, busy_until={a.busy_until!r}",
        ))


def _check_route(
    idx: int,
    a: Assignment,
    scenario: Scenario,
    cost: EdgeCostModel,
    incident: Incident | None,
    violations: list[Violation],
) -> None:
    """Flag empty, disconnected, impassable, or mistargeted routes.

    Also flags total-time / total-distance mismatches against the recomputed
    values, but only when the route's edges are all valid (a broken edge
    makes the recomputation meaningless, so the totals check is skipped).
    The destination check runs for any non-empty route, regardless of whether
    the route is otherwise valid.
    """
    if not a.route.path:
        violations.append(Violation(
            "empty_route", idx, "route.path is empty",
        ))
        return

    route_ok, recomputed_time, recomputed_distance = _walk_route_edges(
        idx, a, scenario, cost, violations,
    )

    if route_ok:
        _check_route_totals(
            idx, a, recomputed_time, recomputed_distance, violations,
        )

    if incident is not None and a.route.path[-1] != incident.location:
        violations.append(Violation(
            "route_wrong_destination", idx,
            f"route ends at {a.route.path[-1]!r}, incident is at "
            f"{incident.location!r}",
        ))


def _walk_route_edges(
    idx: int,
    a: Assignment,
    scenario: Scenario,
    cost: EdgeCostModel,
    violations: list[Violation],
) -> tuple[bool, float, float]:
    """Walk the route's consecutive pairs, flagging bad edges.

    Returns ``(all_edges_valid, recomputed_time, recomputed_distance)``.
    Totals are accumulated only over valid edges; if any edge is missing
    from the graph or impassable, ``all_edges_valid`` is ``False`` and
    callers must skip the totals comparison.
    """
    route_ok = True
    recomputed_time = 0.0
    recomputed_distance = 0.0

    for u, v in zip(a.route.path, a.route.path[1:]):
        road = scenario.graph.road(u, v)
        if road is None:
            violations.append(Violation(
                "route_disconnected", idx,
                f"no road {u!r} -> {v!r}",
            ))
            route_ok = False
            continue
        edge_cost = cost.edge_cost(u, v)
        if edge_cost is None:
            violations.append(Violation(
                "route_impassable", idx,
                f"edge {u!r} -> {v!r} is impassable under current "
                f"cost model",
            ))
            route_ok = False
            continue
        recomputed_time += edge_cost
        recomputed_distance += road.distance

    return route_ok, recomputed_time, recomputed_distance


def _check_route_totals(
    idx: int,
    a: Assignment,
    recomputed_time: float,
    recomputed_distance: float,
    violations: list[Violation],
) -> None:
    """Flag ``route.total_time`` / ``route.total_distance`` inconsistent with recomputation."""
    if abs(recomputed_time - a.route.total_time) > (
        TIME_EPSILON * max(1.0, abs(recomputed_time))
    ):
        violations.append(Violation(
            "route_cost_mismatch", idx,
            f"route.total_time={a.route.total_time!r}, "
            f"recomputed={recomputed_time!r}",
        ))
    if abs(recomputed_distance - a.route.total_distance) > (
        TIME_EPSILON * max(1.0, abs(recomputed_distance))
    ):
        violations.append(Violation(
            "route_distance_mismatch", idx,
            f"route.total_distance={a.route.total_distance!r}, "
            f"recomputed={recomputed_distance!r}",
        ))


def _check_arrival_and_busy(
    idx: int,
    a: Assignment,
    incident: Incident | None,
    violations: list[Violation],
) -> None:
    """Flag arithmetic inconsistencies in arrival / busy-until times.

    ``arrival_time_mismatch`` is checked always (it needs only ``start_time``
    and ``route.total_time``); ``busy_until_mismatch`` needs the incident's
    ``time_required`` and is skipped when the incident is unknown.
    """
    expected_arrival = a.start_time + a.route.total_time
    if abs(a.arrival_time - expected_arrival) > (
        TIME_EPSILON * max(1.0, abs(expected_arrival))
    ):
        violations.append(Violation(
            "arrival_time_mismatch", idx,
            f"arrival={a.arrival_time!r}, start+route={expected_arrival!r}",
        ))
    if incident is not None:
        expected_busy = a.arrival_time + incident.time_required
        if abs(a.busy_until - expected_busy) > (
            TIME_EPSILON * max(1.0, abs(expected_busy))
        ):
            violations.append(Violation(
                "busy_until_mismatch", idx,
                f"busy_until={a.busy_until!r}, arrival+time_req="
                f"{expected_busy!r}",
            ))


def _check_capability(
    idx: int,
    a: Assignment,
    responder: Responder | None,
    incident: Incident | None,
    violations: list[Violation],
) -> None:
    """Flag assignments where the responder cannot perform the incident's capability."""
    if responder is None or incident is None:
        return
    if incident.required_capability not in responder.capabilities:
        violations.append(Violation(
            "capability_mismatch", idx,
            f"{a.responder_id!r} lacks required capability "
            f"{incident.required_capability!r}",
        ))


def _check_online_planning(
    idx: int,
    a: Assignment,
    incident: Incident | None,
    violations: list[Violation],
) -> None:
    """Flag assignments that start before the incident becomes known."""
    if incident is not None and a.start_time + TIME_EPSILON < incident.timestamp:
        violations.append(Violation(
            "future_incident", idx,
            f"start_time={a.start_time!r} < incident.timestamp="
            f"{incident.timestamp!r}",
        ))


# ---------------------------------------------------------------------------
# Per-responder chain checks
# ---------------------------------------------------------------------------

def _check_responder_chains(
    by_responder: dict[str, list[tuple[int, Assignment]]],
    responders_by_id: dict[str, Responder],
    violations: list[Violation],
) -> None:
    """Validate origin, availability, and continuity of each responder's chain.

    Assignments for a responder are considered in chronological order by
    ``start_time`` — the plan's own ordering is irrelevant because chains
    are defined by time.
    """
    for responder_id, entries in by_responder.items():
        entries_sorted = sorted(entries, key=lambda p: p[1].start_time)
        responder = responders_by_id[responder_id]
        _check_first_assignment(entries_sorted[0], responder, violations)
        _check_consecutive_pairs(responder_id, entries_sorted, violations)


def _check_first_assignment(
    first: tuple[int, Assignment],
    responder: Responder,
    violations: list[Violation],
) -> None:
    """Check the first assignment's origin and against ``time_until_available``."""
    first_idx, first_a = first
    if first_a.route.path and first_a.route.path[0] != responder.start_location:
        violations.append(Violation(
            "wrong_origin", first_idx,
            f"first route starts at {first_a.route.path[0]!r}, "
            f"expected {responder.start_location!r}",
        ))
    if first_a.start_time + TIME_EPSILON < responder.time_until_available:
        violations.append(Violation(
            "responder_not_available", first_idx,
            f"start_time={first_a.start_time!r} < "
            f"time_until_available={responder.time_until_available!r}",
        ))


def _check_consecutive_pairs(
    responder_id: str,
    entries_sorted: list[tuple[int, Assignment]],
    violations: list[Violation],
) -> None:
    """Check each (previous, current) pair for chain continuity and overlap.

    * ``chain_broken`` requires both routes to be non-empty (an empty route
      has no endpoints to compare).
    * ``overlap`` is checked regardless of route emptiness; ``busy_until``
      is well-defined even for a same-node assignment.
    """
    for (_prev_idx, prev), (cur_idx, cur) in zip(
        entries_sorted, entries_sorted[1:]
    ):
        if prev.route.path and cur.route.path:
            if cur.route.path[0] != prev.route.path[-1]:
                violations.append(Violation(
                    "chain_broken", cur_idx,
                    f"route starts at {cur.route.path[0]!r}, "
                    f"previous ended at {prev.route.path[-1]!r}",
                ))
        if cur.start_time + TIME_EPSILON < prev.busy_until:
            violations.append(Violation(
                "overlap", cur_idx,
                f"{responder_id!r}: previous busy_until="
                f"{prev.busy_until!r}, next start_time="
                f"{cur.start_time!r}",
            ))


# ---------------------------------------------------------------------------
# Soft constraints (unchanged)
# ---------------------------------------------------------------------------

def deadline_violations(
    plan: Sequence[Assignment], scenario: Scenario
) -> list[Violation]:
    """Return every deadline miss in ``plan`` (soft — reported, not fatal).

    A violation of kind ``"deadline_missed"`` carries the assignment index,
    the incident id, the arrival time, the deadline, and the lateness.
    Unknown incidents are skipped (already reported by :func:`validate_plan`).
    """
    incidents_by_id = {i.incident_id: i for i in scenario.incidents}
    misses: list[Violation] = []
    for idx, a in enumerate(plan):
        incident = incidents_by_id.get(a.incident_id)
        if incident is None:
            continue
        if a.arrival_time > incident.deadline + TIME_EPSILON:
            lateness = a.arrival_time - incident.deadline
            misses.append(Violation(
                "deadline_missed", idx,
                f"{a.incident_id!r}: arrived at {a.arrival_time:.2f}, "
                f"deadline {incident.deadline:.2f}, late by {lateness:.2f}s",
            ))
    return misses