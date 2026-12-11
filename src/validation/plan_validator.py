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
from src.planning.repositioning import Repositioning
from src.planning.routing import Route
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
    move_idx: int = -1


# ---------------------------------------------------------------------------
# Hard constraints — orchestrator
# ---------------------------------------------------------------------------

def validate_plan(
    plan: Sequence[Assignment],
    scenario: Scenario,
    cost: EdgeCostModel,
    *,
    require_shift_completion: bool = False,
    incidents: Sequence[Incident] | None = None,
    repositionings: Sequence[Repositioning] = (),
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
      * responder holds every required skill (A2 superset rule),
      * ``start_time >= incident.timestamp`` (online planning),
      * route ends at ``incident.location``,
      * ``start_time`` falls inside one on-duty interval (when shifts exist);
        with ``require_shift_completion=True`` the whole busy interval must
        also fit inside that same interval.

    Checked per responder:
      * first assignment starts at ``responder.start_location``,
      * first assignment starts at or after ``responder.time_until_available``,
      * each subsequent route starts where the previous one ended,
      * no two assignments overlap in the busy interval ``[start, busy_until]``.
    """
    violations: list[Violation] = []

    responders_by_id = {r.responder_id: r for r in scenario.responders}
    incident_universe = scenario.incidents if incidents is None else incidents
    incidents_by_id = {i.incident_id: i for i in incident_universe}

    by_responder = _build_activity_chains(
        plan, repositionings, responders_by_id
    )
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
        _check_duty(idx, a, responder, require_shift_completion, violations)

    _check_moves(repositionings, scenario, cost, responders_by_id, violations)
    _check_responder_chains(by_responder, responders_by_id, violations)

    return violations


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ChainEntry:
    """One activity in a responder's combined history."""

    route: Route
    start_time: float
    end_time: float
    assignment_idx: int
    move_idx: int

    @property
    def is_move(self) -> bool:
        return self.move_idx >= 0

    def index(self) -> int:
        return self.move_idx if self.is_move else self.assignment_idx


def _build_activity_chains(
    plan: Sequence[Assignment],
    repositionings: Sequence[Repositioning],
    responders_by_id: dict[str, Responder],
) -> dict[str, list[_ChainEntry]]:
    """Group assignments and moves by known responder, sorted by time."""
    by_responder: dict[str, list[_ChainEntry]] = {}
    for idx, a in enumerate(plan):
        if a.responder_id in responders_by_id:
            by_responder.setdefault(a.responder_id, []).append(_ChainEntry(
                route=a.route,
                start_time=a.start_time,
                end_time=a.busy_until,
                assignment_idx=idx,
                move_idx=-1,
            ))
    for idx, move in enumerate(repositionings):
        if move.responder_id in responders_by_id:
            by_responder.setdefault(move.responder_id, []).append(_ChainEntry(
                route=move.route,
                start_time=move.start_time,
                end_time=move.arrival_time,
                assignment_idx=-1,
                move_idx=idx,
            ))
    for entries in by_responder.values():
        entries.sort(key=lambda entry: (
            entry.start_time, entry.assignment_idx, entry.move_idx
        ))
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
    required = incident.required_capabilities
    missing = sorted(required - responder.capabilities)
    if missing:
        violations.append(Violation(
            "capability_mismatch", idx,
            f"{a.responder_id!r} lacks required skill(s) "
            f"{', '.join(repr(s) for s in missing)} "
            f"(incident requires {sorted(required)!r})",
        ))


def _check_duty(
    idx: int,
    a: Assignment,
    responder: Responder | None,
    require_shift_completion: bool,
    violations: list[Violation],
) -> None:
    """Flag assignment starts outside duty and (optionally) shift overruns.

    An empty shift tuple means legacy unrestricted duty, so A1 plans are
    unaffected.  Shifts are half-open: starting at ``shift_end`` is off duty.
    """
    if responder is None or not responder.shift_intervals:
        return
    interval = next(
        (s for s in responder.shift_intervals if s.contains(a.start_time)),
        None,
    )
    if interval is None:
        violations.append(Violation(
            "off_duty_start", idx,
            f"{a.responder_id!r}: start_time={a.start_time!r} is outside "
            f"every shift interval {[(s.start, s.end) for s in responder.shift_intervals]!r}",
        ))
        return
    if (
        require_shift_completion
        and a.busy_until > interval.end + TIME_EPSILON
    ):
        violations.append(Violation(
            "shift_completion_overrun", idx,
            f"{a.responder_id!r}: busy_until={a.busy_until!r} exceeds "
            f"shift_end={interval.end!r}",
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
# Repositioning checks
# ---------------------------------------------------------------------------

def _check_moves(
    moves: Sequence[Repositioning],
    scenario: Scenario,
    cost: EdgeCostModel,
    responders_by_id: dict[str, Responder],
    violations: list[Violation],
) -> None:
    """Independently validate each committed move."""
    for idx, move in enumerate(moves):
        responder = responders_by_id.get(move.responder_id)
        if responder is None:
            violations.append(Violation(
                "move_unknown_responder", -1,
                f"responder {move.responder_id!r} not in scenario",
                move_idx=idx,
            ))
            continue

        if not move.route.path:
            violations.append(Violation(
                "move_empty_route", -1, "move route.path is empty",
                move_idx=idx,
            ))
            continue
        if move.route.path[-1] != move.target_node:
            violations.append(Violation(
                "move_wrong_target", -1,
                f"route ends at {move.route.path[-1]!r}, target is "
                f"{move.target_node!r}",
                move_idx=idx,
            ))

        route_ok = True
        recomputed_time = 0.0
        recomputed_distance = 0.0
        for u, v in zip(move.route.path, move.route.path[1:]):
            road = scenario.graph.road(u, v)
            if road is None:
                violations.append(Violation(
                    "move_route_disconnected", -1,
                    f"no road {u!r} -> {v!r}",
                    move_idx=idx,
                ))
                route_ok = False
                continue
            edge_cost = cost.edge_cost(u, v)
            if edge_cost is None:
                violations.append(Violation(
                    "move_route_impassable", -1,
                    f"edge {u!r} -> {v!r} is impassable",
                    move_idx=idx,
                ))
                route_ok = False
                continue
            recomputed_time += edge_cost
            recomputed_distance += road.distance

        if route_ok:
            if abs(recomputed_time - move.route.total_time) > (
                TIME_EPSILON * max(1.0, abs(recomputed_time))
            ):
                violations.append(Violation(
                    "move_route_cost_mismatch", -1,
                    f"route.total_time={move.route.total_time!r}, "
                    f"recomputed={recomputed_time!r}",
                    move_idx=idx,
                ))
            if abs(recomputed_distance - move.route.total_distance) > (
                TIME_EPSILON * max(1.0, abs(recomputed_distance))
            ):
                violations.append(Violation(
                    "move_route_distance_mismatch", -1,
                    f"route.total_distance={move.route.total_distance!r}, "
                    f"recomputed={recomputed_distance!r}",
                    move_idx=idx,
                ))

        expected_arrival = move.start_time + move.route.total_time
        if abs(move.arrival_time - expected_arrival) > (
            TIME_EPSILON * max(1.0, abs(expected_arrival))
        ):
            violations.append(Violation(
                "move_arrival_time_mismatch", -1,
                f"arrival={move.arrival_time!r}, start+route="
                f"{expected_arrival!r}",
                move_idx=idx,
            ))

        if responder.shift_intervals:
            interval = next(
                (s for s in responder.shift_intervals if s.contains(move.start_time)),
                None,
            )
            if interval is None:
                violations.append(Violation(
                    "move_off_duty", -1,
                    f"start_time={move.start_time!r} is outside every shift",
                    move_idx=idx,
                ))
            elif move.arrival_time > interval.end + TIME_EPSILON:
                violations.append(Violation(
                    "move_shift_completion_overrun", -1,
                    f"arrival={move.arrival_time!r} exceeds "
                    f"shift_end={interval.end!r}",
                    move_idx=idx,
                ))


# ---------------------------------------------------------------------------
# Per-responder chain checks
# ---------------------------------------------------------------------------

def _check_responder_chains(
    by_responder: dict[str, list[_ChainEntry]],
    responders_by_id: dict[str, Responder],
    violations: list[Violation],
) -> None:
    """Validate origin, availability, and continuity of each responder's chain.

    Assignments and moves are considered together in chronological order;
    a move is a fixed activity inserted between incident assignments.
    """
    for responder_id, entries in by_responder.items():
        responder = responders_by_id[responder_id]
        _check_first_activity(entries[0], responder, violations)
        _check_consecutive_pairs(responder_id, entries, violations)


def _check_first_activity(
    first: _ChainEntry,
    responder: Responder,
    violations: list[Violation],
) -> None:
    """Check the first activity's origin and against ``time_until_available``."""
    if first.route.path and first.route.path[0] != responder.start_location:
        violations.append(Violation(
            "wrong_origin", first.index(),
            f"first route starts at {first.route.path[0]!r}, "
            f"expected {responder.start_location!r}",
            move_idx=first.move_idx if first.is_move else -1,
        ))
    if first.start_time + TIME_EPSILON < responder.time_until_available:
        violations.append(Violation(
            "responder_not_available",
            first.assignment_idx,
            f"start_time={first.start_time!r} < "
            f"time_until_available={responder.time_until_available!r}",
            move_idx=first.move_idx,
        ))


def _check_consecutive_pairs(
    responder_id: str,
    entries_sorted: list[_ChainEntry],
    violations: list[Violation],
) -> None:
    """Check each (previous, current) pair for continuity and overlap."""
    for prev, cur in zip(entries_sorted, entries_sorted[1:]):
        if prev.route.path and cur.route.path:
            if cur.route.path[0] != prev.route.path[-1]:
                violations.append(Violation(
                    "chain_broken", cur.index(),
                    f"route starts at {cur.route.path[0]!r}, "
                    f"previous ended at {prev.route.path[-1]!r}",
                    move_idx=cur.move_idx if cur.is_move else -1,
                ))
        if cur.start_time + TIME_EPSILON < prev.end_time:
            violations.append(Violation(
                "overlap", cur.index(),
                f"{responder_id!r}: previous busy_until="
                f"{prev.end_time!r}, next start_time="
                f"{cur.start_time!r}",
                move_idx=cur.move_idx if cur.is_move else -1,
            ))


# ---------------------------------------------------------------------------
# Soft constraints (unchanged)
# ---------------------------------------------------------------------------

def deadline_violations(
    plan: Sequence[Assignment],
    scenario: Scenario,
    *,
    incidents: Sequence[Incident] | None = None,
) -> list[Violation]:
    """Return every deadline miss in ``plan`` (soft — reported, not fatal).

    A violation of kind ``"deadline_missed"`` carries the assignment index,
    the incident id, the arrival time, the deadline, and the lateness.
    Unknown incidents are skipped (already reported by :func:`validate_plan`).
    """
    incident_universe = scenario.incidents if incidents is None else incidents
    incidents_by_id = {i.incident_id: i for i in incident_universe}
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