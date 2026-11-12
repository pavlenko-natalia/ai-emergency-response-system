"""Event-driven simulation engine for online plan generation.

The engine **must not** look at future incidents. Incidents become visible
only when ``now >= incident.timestamp``. Replanning occurs on events
(incident reveals, responder frees), throttled by ``min_replan_interval``.

Design
------
* **Event queue** — a min-heap of ``(time, seq, kind, payload)`` with a
  monotonic counter for deterministic tie-breaking. Seeded with one
  ``INCIDENT`` event per incident, plus one ``RESPONDER_FREE`` event per
  responder that is initially ``Busy``. Committed assignments push a
  ``RESPONDER_FREE`` event at their ``busy_until`` so the clock advances
  to the real end of the plan.

* **Replanning** — on each event, if ``now - last_replan_now >= min_interval``
  (or no replan has happened yet), recompute the plan:

  1. Commit every assignment in the current plan whose ``start_time <= now``
     (it has started; no preemption). Add it to the per-responder chain.
  2. Ask the allocator to plan the pending incidents, seeded with the
     committed chains (``initial_chains=...``).
  3. Merge: committed chains + new assignments.

* **Final replan** — after the event loop, do one replan *ignoring the
  throttle*, so incidents revealed during a throttle window are not lost.

* **Horizon** — events at ``time > horizon`` are skipped (the plan freezes
  at ``horizon``).

* **Outcome classification** — ``now_final = max(last_event_time,
  max(busy_until))``; every known incident is classified as
  ``completed`` (busy_until ≤ now_final), ``in_progress`` (arrival ≤
  now_final < busy_until), or ``unhandled`` (no assignment).
"""
from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass, field
from itertools import count
from typing import Literal
from collections.abc import Callable

from src.config import MIN_REPLAN_INTERVAL_S, TIME_EPSILON
from src.domain.scenario import Scenario
from src.planning.allocation import ConstraintAllocator
from src.planning.routing import Router
from src.planning.schedule import Assignment
from src.planning.travel_time import EdgeCostModel

logger = logging.getLogger(__name__)

TIME_EPSILON = 1e-9

IncidentStatus = Literal["completed", "in_progress", "unhandled", "never_revealed"]


@dataclass(frozen=True)
class IncidentOutcome:
    """Per-incident result at the end of the simulation."""

    incident_id: str
    status: IncidentStatus
    arrival_time: float | None
    deadline_met: bool | None

TimelineEventKind = Literal[
    "incident_revealed",
    "responder_free",
    "commit",
    "assign",
    "reassign",
    "drop",
    "unassigned",
]


@dataclass(frozen=True)
class TimelineEvent:
    """One observable decision or event during simulation.

    Fields are optional and depend on ``kind``; see ``writer._format_timeline_event``
    for which fields each kind uses.
    """

    time: float
    kind: TimelineEventKind
    incident_id: str | None = None
    responder_id: str | None = None
    priority: str | None = None
    location: str | None = None
    deadline: float | None = None
    start_time: float | None = None
    arrival_time: float | None = None
    deadline_met: bool | None = None
    route: tuple[str, ...] | None = None
    reason: str | None = None

@dataclass(frozen=True)
class SimulationConfig:
    """Knobs for the simulation engine."""

    min_replan_interval: float = MIN_REPLAN_INTERVAL_S
    horizon: float = float("inf")

    def __post_init__(self) -> None:
        if self.min_replan_interval < 0:
            raise ValueError("min_replan_interval must be >= 0")
        if self.horizon < 0:
            raise ValueError("horizon must be >= 0")


@dataclass
class SimulationResult:
    """Output of one :class:`SimulationEngine.run` call."""

    final_plan: list[Assignment]
    incident_outcomes: dict[str, IncidentOutcome]
    replans: list[tuple[float, int]]  # (time, #incidents known)
    timeline: list[TimelineEvent] = field(default_factory=list)


class SimulationEngine:
    """Event-driven online planner.

    The engine owns the clock and the event queue; the allocator owns the
    optimisation. The engine never calls the allocator with an incident
    whose ``timestamp > now``.
    """

    def __init__(
        self,
        scenario: Scenario,
        allocator: ConstraintAllocator,
        cost: EdgeCostModel,
        router: Router,
        cfg: SimulationConfig | None = None,
    ) -> None:
        self._scenario = scenario
        self._allocator = allocator
        # Kept for API consistency and future use (e.g. belief updates that
        # change edge costs mid-simulation). The current engine relies on
        # the allocator's own cost / router references.
        self._cost = cost
        self._router = router
        self._cfg = cfg or SimulationConfig()

    # -- public -----------------------------------------------------------

    def run(self) -> SimulationResult:
        heap: list[tuple[float, int, str, object]] = []
        seq = count()

        def push(time: float, kind: str, payload: object) -> None:
            heapq.heappush(heap, (time, next(seq), kind, payload))

        self._seed_event_queue(push)

        known_ids: set[str] = set()
        committed_chains: dict[str, list[Assignment]] = {
            r.responder_id: [] for r in self._scenario.responders
        }
        committed_ids: set[str] = set()
        current_plan: list[Assignment] = []
        last_replan_now: float | None = None
        replans: list[tuple[float, int]] = []
        timeline: list[TimelineEvent] = []
        now: float = 0.0

        while heap:
            time, _, kind, payload = heapq.heappop(heap)
            if time > self._cfg.horizon:
                break
            now = max(now, time)

            if kind == "incident":
                self._record_incident_revealed(payload, timeline)  # type: ignore[arg-type]
                known_ids.add(payload.incident_id)  # type: ignore[union-attr]
            elif kind == "responder_free":
                timeline.append(TimelineEvent(
                    time=now, kind="responder_free",
                    responder_id=str(payload),  # type: ignore[arg-type]
                ))

            self._drain_same_timestamp(heap, time, known_ids, timeline)

            if self._throttle_allows(now, last_replan_now):
                before = {
                    a.incident_id: a for a in current_plan
                    if a.incident_id not in committed_ids
                }
                current_plan, new_committed = self._replan(
                    now, known_ids, current_plan,
                    committed_chains, committed_ids,
                )
                self._record_replan(
                    now, current_plan, new_committed, before, committed_ids,
                    timeline,
                )
                for a in new_committed:
                    if a.busy_until > now + TIME_EPSILON:
                        push(a.busy_until, "responder_free", a.responder_id)
                last_replan_now = now
                replans.append((now, len(known_ids)))

        # Final replan: catch incidents revealed during a throttle window.
        before = {
            a.incident_id: a for a in current_plan
            if a.incident_id not in committed_ids
        }
        current_plan, new_committed = self._replan(
            now, known_ids, current_plan,
            committed_chains, committed_ids,
        )
        self._record_replan(
            now, current_plan, new_committed, before, committed_ids, timeline,
        )
        replans.append((now, len(known_ids)))

        now_final = self._compute_now_final(now, current_plan)
        outcomes = self._classify_outcomes(now_final, known_ids, current_plan)

        self._record_unassigned(now_final, known_ids, outcomes, timeline)

        return SimulationResult(
            final_plan=list(current_plan),
            incident_outcomes=outcomes,
            replans=replans,
            timeline=timeline,
        )

    # -- event-loop helpers ----------------------------------------------

    def _seed_event_queue(
        self, push: Callable[[float, str, object], None]
    ) -> None:
        """Enqueue the initial events: one per incident, one per busy responder.

        Incidents are queued at their ``timestamp``; initially-busy responders
        at their ``time_until_available``. Free responders at ``t = 0`` require
        no event — they are simply absent from the queue and picked up at the
        first incident reveal.
        """
        for inc in self._scenario.incidents:
            push(inc.timestamp, "incident", inc)
        for r in self._scenario.responders:
            if r.availability.value == "Busy" and r.time_until_available > 0:
                push(r.time_until_available, "responder_free", r.responder_id)

    def _drain_same_timestamp(
            self,
            heap: list[tuple[float, int, str, object]],
            time: float,
            known_ids: set[str],
            timeline: list[TimelineEvent],
    ) -> None:
        """Reveal every other event at essentially the same timestamp.

        Incidents with identical timestamps are physically revealed at the
        same instant; planning after seeing only the first one would produce
        artificially late starts for the rest. ``responder_free`` events at
        the same instant are no-ops here (the allocator reads chain state
        directly, not free/busy flags), so draining them is safe.
        """
        while heap and abs(heap[0][0] - time) < TIME_EPSILON:
            _, _, kind, payload = heapq.heappop(heap)
            if kind == "incident":
                self._record_incident_revealed(payload, timeline)  # type: ignore[arg-type]
                known_ids.add(payload.incident_id)  # type: ignore[union-attr]
            elif kind == "responder_free":
                timeline.append(TimelineEvent(
                    time=time, kind="responder_free",
                    responder_id=str(payload),  # type: ignore[arg-type]
                ))

    def _throttle_allows(
        self, now: float, last_replan_now: float | None
    ) -> bool:
        """Whether ``min_replan_interval`` permits a replan at ``now``."""
        return (
            last_replan_now is None
            or now - last_replan_now >= self._cfg.min_replan_interval - TIME_EPSILON
        )

    def _compute_now_final(
        self, now: float, current_plan: list[Assignment]
    ) -> float:
        """Effective end of the simulation: the later of ``now`` and the last busy_until.

        Ensures every assignment whose ``busy_until <= now_final`` is
        classified ``completed`` — without this, a plan whose last assignment
        finishes after the last event would report completions as in-progress.
        """
        if not current_plan:
            return now
        return max(now, max(a.busy_until for a in current_plan))

    # -- timeline recording -----------------------------------------------

    def _record_incident_revealed(
        self, incident: object, timeline: list[TimelineEvent]
    ) -> None:
        inc = incident  # duck-typed: has .incident_id, .priority, .location, .deadline
        timeline.append(TimelineEvent(
            time=inc.timestamp,  # type: ignore[union-attr]
            kind="incident_revealed",
            incident_id=inc.incident_id,  # type: ignore[union-attr]
            priority=inc.priority.value,  # type: ignore[union-attr]
            location=inc.location,  # type: ignore[union-attr]
            deadline=inc.deadline,  # type: ignore[union-attr]
        ))

    def _record_replan(
        self,
        now: float,
        new_plan: list[Assignment],
        new_committed: list[Assignment],
        old_candidates: dict[str, Assignment],
        committed_ids: set[str],
        timeline: list[TimelineEvent],
    ) -> None:
        """Diff the previous candidate set against the new plan."""
        new_candidates = {
            a.incident_id: a for a in new_plan
            if a.incident_id not in committed_ids
        }
        incident_map = {i.incident_id: i for i in self._scenario.incidents}

        for a in new_committed:
            inc = incident_map[a.incident_id]
            timeline.append(TimelineEvent(
                time=now, kind="commit",
                responder_id=a.responder_id,
                incident_id=a.incident_id,
                start_time=a.start_time,
                arrival_time=a.arrival_time,
                deadline_met=a.arrival_time <= inc.deadline + TIME_EPSILON,
            ))

        for iid, a in new_candidates.items():
            inc = incident_map[iid]
            met = a.arrival_time <= inc.deadline + TIME_EPSILON
            if iid not in old_candidates:
                timeline.append(TimelineEvent(
                    time=now, kind="assign",
                    responder_id=a.responder_id,
                    incident_id=iid,
                    start_time=a.start_time,
                    arrival_time=a.arrival_time,
                    deadline_met=met,
                    route=tuple(a.route.path),
                ))
            else:
                old = old_candidates[iid]
                if (
                    old.responder_id != a.responder_id
                    or abs(old.start_time - a.start_time) > TIME_EPSILON
                ):
                    timeline.append(TimelineEvent(
                        time=now, kind="reassign",
                        responder_id=a.responder_id,
                        incident_id=iid,
                        start_time=a.start_time,
                        arrival_time=a.arrival_time,
                        deadline_met=met,
                        route=tuple(a.route.path),
                    ))

        newly_committed_ids = {a.incident_id for a in new_committed}
        for iid in old_candidates:
            if iid in new_candidates:
                continue
            if iid in newly_committed_ids:
                continue
            timeline.append(TimelineEvent(
                time=now, kind="drop",
                incident_id=iid,
                reason="candidate removed during replan",
            ))

    def _record_unassigned(
        self,
        now_final: float,
        known_ids: set[str],
        outcomes: dict[str, IncidentOutcome],
        timeline: list[TimelineEvent],
    ) -> None:
        """Emit one ``unassigned`` event per revealed-but-never-assigned incident."""
        incident_map = {i.incident_id: i for i in self._scenario.incidents}
        for iid, outcome in outcomes.items():
            if outcome.status != "unhandled":
                continue
            inc = incident_map[iid]
            timeline.append(TimelineEvent(
                time=now_final, kind="unassigned",
                incident_id=iid,
                priority=inc.priority.value,
                location=inc.location,
                deadline=inc.deadline,
                reason=f"required_capability={inc.required_capability!r}",
            ))

    # -- internals --------------------------------------------------------

    def _replan(
        self,
        now: float,
        known_ids: set[str],
        current_plan: list[Assignment],
        committed_chains: dict[str, list[Assignment]],
        committed_ids: set[str],
    ) -> tuple[list[Assignment], list[Assignment]]:
        """Commit started assignments, then re-plan pending incidents.

        Returns ``(new_plan, newly_committed_assignments)``.
        """
        new_committed = [
            a for a in current_plan
            if a.start_time <= now + TIME_EPSILON and a.incident_id not in committed_ids
        ]
        for a in new_committed:
            committed_chains[a.responder_id].append(a)
            committed_ids.add(a.incident_id)
        for chain in committed_chains.values():
            chain.sort(key=lambda a: a.start_time)

        pending = [
            inc for inc in self._scenario.incidents
            if inc.incident_id in known_ids
            and inc.incident_id not in committed_ids
        ]

        if pending:
            result = self._allocator.allocate(
                pending, now=now, initial_chains=committed_chains,
            )
            new_plan = [
                a for chain in committed_chains.values() for a in chain
            ] + list(result.assignments)
        else:
            new_plan = [
                a for chain in committed_chains.values() for a in chain
            ]

        new_plan.sort(key=lambda a: (
            a.start_time, a.responder_id, a.incident_id,
        ))
        return new_plan, new_committed

    def _classify_outcomes(
        self,
        now_final: float,
        known_ids: set[str],
        current_plan: list[Assignment],
    ) -> dict[str, IncidentOutcome]:
        by_incident = {a.incident_id: a for a in current_plan}
        outcomes: dict[str, IncidentOutcome] = {}
        for inc in self._scenario.incidents:
            iid = inc.incident_id
            if iid not in known_ids:
                outcomes[iid] = IncidentOutcome(iid, "never_revealed", None, None)
                continue
            a = by_incident.get(iid)
            if a is None:
                outcomes[iid] = IncidentOutcome(iid, "unhandled", None, None)
                continue
            on_time = a.arrival_time <= inc.deadline + TIME_EPSILON
            if a.busy_until <= now_final + TIME_EPSILON:
                outcomes[iid] = IncidentOutcome(
                    iid, "completed", a.arrival_time, on_time,
                )
            else:
                outcomes[iid] = IncidentOutcome(
                    iid, "in_progress", a.arrival_time, on_time,
                )
        return outcomes