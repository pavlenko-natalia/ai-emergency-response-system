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
import math
from dataclasses import dataclass, field
from itertools import count
from typing import Literal
from collections.abc import Callable, Sequence

from src.config import MIN_REPLAN_INTERVAL_S, TIME_EPSILON
from src.domain.entities import Incident, Responder
from src.domain.scenario import Scenario
from src.planning.allocation import ConstraintAllocator
from src.planning.repositioning import (
    Repositioning,
    RepositioningContext,
    RepositioningPolicy,
)
from src.planning.routing import Router
from src.planning.schedule import Activity, Assignment
from src.planning.travel_time import EdgeCostModel
from src.simulation.feed import IncidentFeed, StaticIncidentFeed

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
    "shift_start",
    "policy_tick",
    "reposition",
    "reposition_arrived",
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
    district: int | None = None
    predicted_value: float | None = None

@dataclass(frozen=True)
class SimulationConfig:
    """Knobs for the simulation engine."""

    min_replan_interval: float = MIN_REPLAN_INTERVAL_S
    horizon: float = float("inf")
    policy_tick: float = 300.0
    max_move_duration_s: float = 600.0

    def __post_init__(self) -> None:
        if self.min_replan_interval < 0:
            raise ValueError("min_replan_interval must be >= 0")
        if self.horizon < 0:
            raise ValueError("horizon must be >= 0")
        if self.policy_tick <= 0:
            raise ValueError("policy_tick must be > 0")
        if self.max_move_duration_s < 0:
            raise ValueError("max_move_duration_s must be >= 0")


@dataclass
class SimulationResult:
    """Output of one :class:`SimulationEngine.run` call."""

    final_plan: list[Assignment]
    incident_outcomes: dict[str, IncidentOutcome]
    replans: list[tuple[float, int]]  # (time, #incidents known)
    timeline: list[TimelineEvent] = field(default_factory=list)
    # Static replay: every scenario incident (including never-revealed ones).
    # Generator mode: only incidents actually released by the feed.
    incident_universe: list[Incident] = field(default_factory=list)
    # Moves are not assignments; they are audited separately.
    repositionings: list[Repositioning] = field(default_factory=list)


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
        feed: IncidentFeed | None = None,
        repositioner: RepositioningPolicy | None = None,
    ) -> None:
        self._scenario = scenario
        self._allocator = allocator
        # Kept for API consistency and future use (e.g. belief updates that
        # change edge costs mid-simulation). The current engine relies on
        # the allocator's own cost / router references.
        self._cost = cost
        self._router = router
        self._cfg = cfg or SimulationConfig()
        self._feed: IncidentFeed = feed or StaticIncidentFeed(scenario.incidents)
        self._repositioner = repositioner

    # -- public -----------------------------------------------------------

    def run(self) -> SimulationResult:
        heap: list[tuple[float, int, str, object]] = []
        seq = count()

        def push(time: float, kind: str, payload: object) -> None:
            heapq.heappush(heap, (time, next(seq), kind, payload))

        self._seed_event_queue(push)

        released: dict[str, Incident] = {}
        activity_chains: dict[str, list[Activity]] = {
            r.responder_id: [] for r in self._scenario.responders
        }
        repositionings: list[Repositioning] = []
        committed_ids: set[str] = set()
        current_plan: list[Assignment] = []
        last_replan_now: float | None = None
        replans: list[tuple[float, int]] = []
        timeline: list[TimelineEvent] = []
        now: float = 0.0
        pending_replan = False

        while heap:
            time, _, kind, payload = heapq.heappop(heap)
            if time > self._cfg.horizon:
                break
            now = max(now, time)

            if kind == "feed_poll":
                new_incidents = self._poll_feed(now, released, timeline)
                pending_replan = pending_replan or bool(new_incidents)
                next_poll = self._feed.next_release_time(now)
                if next_poll is not None and next_poll <= self._cfg.horizon:
                    push(next_poll, "feed_poll", None)
            elif kind == "responder_free":
                timeline.append(TimelineEvent(
                    time=now, kind="responder_free",
                    responder_id=str(payload),  # type: ignore[arg-type]
                ))
                pending_replan = True
            elif kind == "shift_start":
                timeline.append(TimelineEvent(
                    time=now, kind="shift_start",
                    responder_id=str(payload),  # type: ignore[arg-type]
                ))
                pending_replan = True
            elif kind == "reposition_arrived":
                responder_id, location = self._arrival_payload(payload)
                timeline.append(TimelineEvent(
                    time=now, kind="reposition_arrived",
                    responder_id=responder_id, location=location,
                ))
                pending_replan = True
            elif kind == "policy_tick":
                self._run_policy(
                    now, released, current_plan, activity_chains,
                    repositionings, timeline, push,
                )

            if self._drain_same_timestamp(
                heap, time, released, timeline, push,
                current_plan, activity_chains, repositionings,
            ):
                pending_replan = True

            if pending_replan and self._throttle_allows(now, last_replan_now):
                before = {
                    a.incident_id: a for a in current_plan
                    if a.incident_id not in committed_ids
                }
                current_plan, new_committed = self._replan(
                    now, released, current_plan,
                    activity_chains, committed_ids,
                )
                self._record_replan(
                    now, current_plan, new_committed, before, committed_ids,
                    released, timeline,
                )
                for a in new_committed:
                    if a.busy_until > now + TIME_EPSILON:
                        push(a.busy_until, "responder_free", a.responder_id)
                last_replan_now = now
                pending_replan = False
                replans.append((now, len(released)))
                self._run_policy(
                    now, released, current_plan, activity_chains,
                    repositionings, timeline, push,
                )

        # Final replan: catch incidents revealed during a throttle window.
        before = {
            a.incident_id: a for a in current_plan
            if a.incident_id not in committed_ids
        }
        current_plan, new_committed = self._replan(
            now, released, current_plan,
            activity_chains, committed_ids,
        )
        self._record_replan(
            now, current_plan, new_committed, before, committed_ids,
            released, timeline,
        )
        replans.append((now, len(released)))

        universe = (
            list(self._scenario.incidents)
            if isinstance(self._feed, StaticIncidentFeed)
            else list(released.values())
        )

        now_final = self._compute_now_final(now, current_plan)
        outcomes = self._classify_outcomes(now_final, released, universe, current_plan)

        self._record_unassigned(now_final, released, outcomes, timeline)

        return SimulationResult(
            final_plan=list(current_plan),
            incident_outcomes=outcomes,
            replans=replans,
            timeline=timeline,
            incident_universe=universe,
            repositionings=repositionings,
        )

    # -- event-loop helpers ----------------------------------------------

    def _seed_event_queue(
        self, push: Callable[[float, str, object], None]
    ) -> None:
        """Enqueue the initial events: first feed poll, busy responders, shifts.

        The feed owns incident timing.  A poll at ``t = 0`` lets the engine
        reveal already-occurred incidents immediately.  Responders whose
        shift starts later produce a ``shift_start`` event so waiting
        incidents are reconsidered when new capacity appears.
        """
        push(0.0, "feed_poll", None)
        for r in self._scenario.responders:
            if r.availability.value == "Busy" and r.time_until_available > 0:
                push(r.time_until_available, "responder_free", r.responder_id)
            for interval in r.shift_intervals:
                if interval.start > 0:
                    push(interval.start, "shift_start", r.responder_id)

        if self._repositioner is not None and math.isfinite(self._cfg.horizon):
            tick = self._cfg.policy_tick
            while tick <= self._cfg.horizon + TIME_EPSILON:
                push(tick, "policy_tick", None)
                tick += self._cfg.policy_tick

    def _poll_feed(
        self,
        now: float,
        released: dict[str, Incident],
        timeline: list[TimelineEvent],
    ) -> list[Incident]:
        """Poll the feed once; reveal each returned incident exactly once."""
        new_incidents = self._feed.poll(now)
        for incident in new_incidents:
            if incident.incident_id in released:
                raise ValueError(
                    f"feed released duplicate incident "
                    f"{incident.incident_id!r}"
                )
            released[incident.incident_id] = incident
            # Generator mode observes the row at poll time, not at the
            # historical timestamp that produced it.
            self._record_incident_revealed(incident, now, timeline)
        return new_incidents

    def _drain_same_timestamp(
            self,
            heap: list[tuple[float, int, str, object]],
            time: float,
            released: dict[str, Incident],
            timeline: list[TimelineEvent],
            push: Callable[[float, str, object], None],
            current_plan: list[Assignment],
            activity_chains: dict[str, list[Activity]],
            repositionings: list[Repositioning],
    ) -> bool:
        """Process every other event at essentially the same timestamp.

        Returns whether a replan-triggering event was drained.  Feed polls
        are scheduled one at a time by the main loop, so they never appear
        here.
        """
        triggered = False
        while heap and abs(heap[0][0] - time) < TIME_EPSILON:
            _, _, kind, payload = heapq.heappop(heap)
            if kind == "feed_poll":
                new_incidents = self._poll_feed(time, released, timeline)
                next_poll = self._feed.next_release_time(time)
                if next_poll is not None and next_poll <= self._cfg.horizon:
                    push(next_poll, "feed_poll", None)
                triggered = triggered or bool(new_incidents)
            elif kind == "responder_free":
                timeline.append(TimelineEvent(
                    time=time, kind="responder_free",
                    responder_id=str(payload),  # type: ignore[arg-type]
                ))
                triggered = True
            elif kind == "shift_start":
                timeline.append(TimelineEvent(
                    time=time, kind="shift_start",
                    responder_id=str(payload),  # type: ignore[arg-type]
                ))
                triggered = True
            elif kind == "reposition_arrived":
                responder_id, location = self._arrival_payload(payload)
                timeline.append(TimelineEvent(
                    time=time, kind="reposition_arrived",
                    responder_id=responder_id, location=location,
                ))
                triggered = True
            elif kind == "policy_tick":
                self._run_policy(
                    time, released, current_plan, activity_chains,
                    repositionings, timeline, push,
                )
        return triggered

    def _throttle_allows(
        self, now: float, last_replan_now: float | None
    ) -> bool:
        """Whether ``min_replan_interval`` permits a replan at ``now``."""
        return (
            last_replan_now is None
            or now - last_replan_now >= self._cfg.min_replan_interval - TIME_EPSILON
        )

    # -- repositioning ----------------------------------------------------

    def _run_policy(
        self,
        now: float,
        released: dict[str, Incident],
        current_plan: list[Assignment],
        activity_chains: dict[str, list[Activity]],
        repositionings: list[Repositioning],
        timeline: list[TimelineEvent],
        push: Callable[[float, str, object], None],
    ) -> None:
        """Ask the policy for moves and commit every valid proposal."""
        if self._repositioner is None:
            return
        context = RepositioningContext(
            now=now,
            horizon=self._cfg.horizon,
            known_incidents=tuple(released.values()),
            current_plan=tuple(current_plan),
            chains=activity_chains,
            repositionings=repositionings,
            scenario=self._scenario,
            cost=self._cost,
            router=self._router,
        )
        for responder in self._scenario.responders:
            chain = activity_chains[responder.responder_id]
            if not self._eligible_for_move(
                responder, chain, current_plan, now
            ):
                continue
            proposed = self._repositioner.propose(
                context, responder, tuple(chain)
            )
            if proposed is None:
                continue
            if not self._validate_move(
                proposed, responder, chain, current_plan, now
            ):
                continue
            self._commit_move(
                proposed, now, activity_chains, repositionings,
                timeline, push,
            )

    def _eligible_for_move(
        self,
        responder: Responder,
        chain: Sequence[Activity],
        current_plan: Sequence[Assignment],
        now: float,
    ) -> bool:
        if not responder.is_on_duty(now):
            return False
        if max(responder.time_until_available, 0.0) > now + TIME_EPSILON:
            return False
        if chain and chain[-1].end_time > now + TIME_EPSILON:
            return False
        for assignment in current_plan:
            if (
                assignment.responder_id == responder.responder_id
                and assignment.end_time > now + TIME_EPSILON
            ):
                return False
        return True

    def _validate_move(
        self,
        move: Repositioning,
        responder: Responder,
        chain: Sequence[Activity],
        current_plan: Sequence[Assignment],
        now: float,
    ) -> bool:
        """Defensively validate a policy proposal before committing it."""
        def reject(reason: str) -> bool:
            logger.warning(
                "skipping repositioning for %s: %s",
                responder.responder_id, reason,
            )
            return False

        if move.responder_id != responder.responder_id:
            return reject("responder id does not match")
        position = (
            responder.start_location if not chain
            else chain[-1].route.path[-1]
        )
        if not move.route.path or move.route.path[0] != position:
            actual = move.route.path[0] if move.route.path else None
            return reject(
                f"route starts at {actual!r}, expected {position!r}"
            )
        if abs(move.start_time - now) > TIME_EPSILON:
            return reject(f"start_time={move.start_time} does not equal now={now}")
        if move.arrival_time > self._cfg.horizon + TIME_EPSILON:
            return reject("arrival is beyond the simulation horizon")
        if move.route.total_time > self._cfg.max_move_duration_s + TIME_EPSILON:
            return reject(
                f"duration {move.route.total_time} exceeds "
                f"max_move_duration_s={self._cfg.max_move_duration_s}"
            )
        if chain and move.start_time + TIME_EPSILON < chain[-1].end_time:
            return reject("move overlaps the previous activity")
        if responder.shift_intervals:
            interval = next(
                (s for s in responder.shift_intervals if s.contains(move.start_time)),
                None,
            )
            if interval is None:
                return reject("move does not start on duty")
            if move.arrival_time > interval.end + TIME_EPSILON:
                return reject("move does not fit inside one shift")
        for assignment in current_plan:
            if assignment.responder_id != responder.responder_id:
                continue
            if (
                move.start_time < assignment.end_time - TIME_EPSILON
                and move.arrival_time > assignment.start_time + TIME_EPSILON
            ):
                return reject("move overlaps a planned assignment")
        return True

    def _commit_move(
        self,
        move: Repositioning,
        now: float,
        activity_chains: dict[str, list[Activity]],
        repositionings: list[Repositioning],
        timeline: list[TimelineEvent],
        push: Callable[[float, str, object], None],
    ) -> None:
        activity_chains[move.responder_id].append(move)
        activity_chains[move.responder_id].sort(key=lambda a: a.start_time)
        repositionings.append(move)
        timeline.append(TimelineEvent(
            time=now,
            kind="reposition",
            responder_id=move.responder_id,
            location=move.target_node,
            district=move.district,
            start_time=move.start_time,
            arrival_time=move.arrival_time,
            route=tuple(move.route.path),
            reason=move.reason,
            predicted_value=move.predicted_value,
        ))
        push(
            move.arrival_time,
            "reposition_arrived",
            (move.responder_id, move.target_node),
        )

    @staticmethod
    def _arrival_payload(payload: object) -> tuple[str, str | None]:
        if (
            isinstance(payload, tuple)
            and len(payload) == 2
            and isinstance(payload[0], str)
        ):
            location = (
                str(payload[1]) if payload[1] is not None else None
            )
            return payload[0], location
        return str(payload), None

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
        self,
        incident: Incident,
        revealed_at: float,
        timeline: list[TimelineEvent],
    ) -> None:
        timeline.append(TimelineEvent(
            time=revealed_at,
            kind="incident_revealed",
            incident_id=incident.incident_id,
            priority=incident.priority.value,
            location=incident.location,
            deadline=incident.deadline,
        ))

    def _record_replan(
        self,
        now: float,
        new_plan: list[Assignment],
        new_committed: list[Assignment],
        old_candidates: dict[str, Assignment],
        committed_ids: set[str],
        released: dict[str, Incident],
        timeline: list[TimelineEvent],
    ) -> None:
        """Diff the previous candidate set against the new plan."""
        new_candidates = {
            a.incident_id: a for a in new_plan
            if a.incident_id not in committed_ids
        }
        incident_map = released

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
        released: dict[str, Incident],
        outcomes: dict[str, IncidentOutcome],
        timeline: list[TimelineEvent],
    ) -> None:
        """Emit one ``unassigned`` event per revealed-but-never-assigned incident."""
        incident_map = released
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
        released: dict[str, Incident],
        current_plan: list[Assignment],
        activity_chains: dict[str, list[Activity]],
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
            activity_chains[a.responder_id].append(a)
            committed_ids.add(a.incident_id)
        for chain in activity_chains.values():
            chain.sort(key=lambda a: a.start_time)

        pending = [
            inc for iid, inc in released.items()
            if iid not in committed_ids
        ]

        committed_assignments = [
            a for chain in activity_chains.values()
            for a in chain if isinstance(a, Assignment)
        ]
        if pending:
            result = self._allocator.allocate(
                pending,
                now=now,
                initial_chains=activity_chains,
                incident_universe=list(released.values()),
            )
            new_plan = committed_assignments + list(result.assignments)
        else:
            new_plan = committed_assignments

        new_plan.sort(key=lambda a: (
            a.start_time, a.responder_id, a.incident_id,
        ))
        return new_plan, new_committed

    def _classify_outcomes(
        self,
        now_final: float,
        released: dict[str, Incident],
        universe: Sequence[Incident],
        current_plan: list[Assignment],
    ) -> dict[str, IncidentOutcome]:
        by_incident = {a.incident_id: a for a in current_plan}
        outcomes: dict[str, IncidentOutcome] = {}
        for inc in universe:
            iid = inc.incident_id
            if iid not in released:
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