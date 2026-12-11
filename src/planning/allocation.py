"""Constraint-based allocation: assign responders to incidents via CSP/COP.

Model
-----
* **Variables** — incidents (only those in ``known_incidents``).
* **Domains** — responders whose capability set contains the incident's
  required capability and for whom ``compute_transit`` returns a feasible
  assignment given the current chains.
* **Hard constraints** — capability match, no overlap on the same responder
  (by chaining), each incident assigned to at most one responder.
* **Soft constraints** — deadlines (penalised in the objective), response
  time (small tie-break in the objective).

Objective (maximised) — per assigned incident ``i`` on assignment ``a``:

    lateness       = max(0, a.arrival_time − i.deadline)
    base           = priority_weights[i.priority]
    if lateness == 0:
        adjusted   = base
    else:
        adjusted   = max(assign_score_floor,
                         base − late_arrival_penalty · lateness)
    response_time  = max(0, a.arrival_time − i.timestamp)
    score(a, i)    = adjusted − response_time_weight · response_time

Total objective = ``Σ score(a, i)`` over assigned incidents; unassigned
incidents contribute 0.

Search
------
Branch-and-bound with backtracking over assignments.

1. **MRV** — pick the unassigned incident with the fewest currently
   feasible responders. Ties broken by **highest priority weight**,
   then lowest ``incident_id`` (the latter via ``sorted(unassigned_ids)``
   iteration order). The priority tie-break matters for chain-based
   problems: when two incidents compete for the same scarce responder,
   processing the higher-priority one first lets the CSP explore the
   "chain the lower-priority one after" branch, which would be pruned
   if the order were reversed.
2. **LCV** — order the candidate responders by how many other incidents
   they would make infeasible if chosen (fewest first). If
   ``len(domain) * len(remaining)`` exceeds ``lcv_simulation_budget``,
   fall back to shortest-travel-time ordering.
3. **Branch** — try each candidate (apply → recurse → undo), then try
   leaving the incident unassigned.
4. **Bound** — upper bound = ``state.score + Σ priority_weight[unassigned]``;
   prune if ≤ best-so-far.

Guarded by ``max_backtrack_nodes``; exceeding it returns the best plan
found so far with a WARNING log.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.config import LATE_ARRIVAL_PENALTY, PRIORITY_WEIGHTS, TIME_EPSILON
from src.domain.entities import Incident, Priority, Responder
from src.domain.scenario import Scenario
from src.planning.routing import Route, Router
from src.planning.schedule import (
    Activity,
    Assignment,
    compute_transit,
    earliest_on_duty_start,
)
from src.planning.travel_time import EdgeCostModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AllocationConfig:
    """Knobs for the CSP allocator and its objective."""

    priority_weights: dict[Priority, float] = field(
        default_factory=lambda: dict(PRIORITY_WEIGHTS)
    )
    late_arrival_penalty: float = LATE_ARRIVAL_PENALTY
    response_time_weight: float = 1e-4
    assign_score_floor: float = 0.1
    max_backtrack_nodes: int = 200_000
    lcv_simulation_budget: int = 500
    require_shift_completion: bool = False

    def __post_init__(self) -> None:
        if set(Priority) - set(self.priority_weights):
            missing = sorted(
                (set(Priority) - set(self.priority_weights)),
                key=lambda p: p.value,
            )
            raise ValueError(
                f"priority_weights missing: {[p.value for p in missing]}"
            )
        if self.late_arrival_penalty < 0:
            raise ValueError("late_arrival_penalty must be >= 0")
        if self.response_time_weight < 0:
            raise ValueError("response_time_weight must be >= 0")
        if self.assign_score_floor < 0:
            raise ValueError("assign_score_floor must be >= 0")
        if self.max_backtrack_nodes < 1:
            raise ValueError("max_backtrack_nodes must be >= 1")
        if self.lcv_simulation_budget < 0:
            raise ValueError("lcv_simulation_budget must be >= 0")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class AllocationResult:
    """Output of one allocation call."""

    assignments: list[Assignment]
    unassigned_incident_ids: list[str]
    objective_value: float


# ---------------------------------------------------------------------------
# Internal search state
# ---------------------------------------------------------------------------

@dataclass
class _SearchState:
    chains: dict[str, list[Activity]]
    assignment_map: dict[str, Assignment]
    score: float


@dataclass
class _Best:
    score: float
    assignments: dict[str, Assignment]


# ---------------------------------------------------------------------------
# Allocator
# ---------------------------------------------------------------------------

def _score_assignment(
    assignment: Assignment, incident: Incident, cfg: AllocationConfig
) -> float:
    """Score of one assignment.

    * On-time arrival → ``priority_weight``.
    * Late arrival     → ``max(assign_score_floor, priority_weight − penalty·lateness)``.
    * Always subtract ``response_time_weight · response_time``.

    Shared by CSP and greedy so the comparison in the report is apples-to-apples.
    """
    base = cfg.priority_weights[incident.priority]
    lateness = max(0.0, assignment.arrival_time - incident.deadline)
    if lateness <= TIME_EPSILON:
        adjusted = base
    else:
        adjusted = max(
            cfg.assign_score_floor,
            base - cfg.late_arrival_penalty * lateness,
        )
    response_time = max(0.0, assignment.arrival_time - incident.timestamp)
    return adjusted - cfg.response_time_weight * response_time

class ConstraintAllocator:
    """CSP/COP backtracking allocator with MRV, LCV, and branch-and-bound."""

    def __init__(
            self,
            scenario: Scenario,
            cost: EdgeCostModel,
            router: Router,
            cfg: AllocationConfig | None = None,
    ) -> None:
        self._scenario = scenario
        self._cost = cost
        self._router = router
        self._cfg = cfg or AllocationConfig()

        self._all_incidents: dict[str, Incident] = {
            i.incident_id: i for i in scenario.incidents
        }

        self._capability_map: dict[str, list[Responder]] = {}
        for r in scenario.responders:
            for cap in r.capabilities:
                self._capability_map.setdefault(cap, []).append(r)

        # A2: an incident may require several skills at once.  The responder
        # must hold the *full* superset.  Cache by the required-skill set so
        # CSP and LCV reuse the same candidate list.
        self._eligible_cache: dict[frozenset[str], list[Responder]] = {}

        self._incident_map: dict[str, Incident] = {}
        # The cost model is static for a simulation, so routes can be reused
        # across replans.  (If beliefs ever change mid-run, this cache must be
        # invalidated explicitly.)
        self._route_cache: dict[tuple[str, str], Route | None] = {}
        self._now: float = 0.0
        # Diagnostic trace (for tests / report).
        self._trace_picks: list[str] = []
        self._trace_domains: list[list[str]] = []

    # -- capability domain -------------------------------------------------

    def _eligible_responders(
        self, required: frozenset[str]
    ) -> list[Responder]:
        """Responders holding *every* required skill, in scenario order."""
        cached = self._eligible_cache.get(required)
        if cached is None:
            cached = [
                r for r in self._scenario.responders
                if required <= r.capabilities
            ]
            self._eligible_cache[required] = cached
        return cached

    # -- public ------------------------------------------------------------

    def allocate(
            self,
            known_incidents: Sequence[Incident],
            *,
            now: float = 0.0,
            initial_chains: dict[str, Sequence[Activity]] | None = None,
            incident_universe: Sequence[Incident] | None = None,
    ) -> AllocationResult:
        """Assign ``known_incidents`` to responders, respecting constraints.

        Parameters
        ----------
        known_incidents
            The incidents **visible** at planning time and not yet handled.
            Future-timestamped incidents must be filtered by the caller
            (Stage 12's :class:`SimulationEngine` does this).
        now
            Current simulation time. ``compute_transit`` will not schedule
            any start before ``now``. Default ``0.0`` = offline planning.
        initial_chains
            Optional per-responder committed chains (Stage 12 replans).
            When provided, these assignments are treated as *fixed* — the
            search never undoes or modifies them, it only extends the
            chains with new incidents. ``None`` (default) = empty chains.
        incident_universe
            Incidents already known to the simulation, used to score
            committed chains.  Required in generator mode, where
            ``scenario.incidents`` is empty because future rows are never
            pre-loaded.  Defaults to the scenario incidents.
        """
        self._incident_map = {i.incident_id: i for i in known_incidents}
        self._score_map = {
            i.incident_id: i
            for i in (
                list(incident_universe)
                if incident_universe is not None
                else list(self._all_incidents.values())
            )
        }
        # Known scenarios may still contain incidents not present in the
        # universe argument; keep them for scoring committed chains.
        self._score_map.update(self._all_incidents)
        self._now = now
        self._trace_picks = []
        self._trace_domains = []

        if initial_chains is None:
            chains_init: dict[str, list[Activity]] = {
                r.responder_id: [] for r in self._scenario.responders
            }
            initial_score = 0.0
        else:
            chains_init = {
                rid: list(chain) for rid, chain in initial_chains.items()
            }
            for r in self._scenario.responders:
                chains_init.setdefault(r.responder_id, [])
            unknown = set(chains_init) - {
                r.responder_id for r in self._scenario.responders
            }
            if unknown:
                raise ValueError(
                    f"initial_chains contains unknown responders: {unknown}"
                )
            initial_score = sum(
                self._score_initial_chain(chain)
                for chain in chains_init.values()
            )

        if not self._incident_map:
            return AllocationResult(
                assignments=[],
                unassigned_incident_ids=[],
                objective_value=initial_score,
            )

        state = _SearchState(
            chains=chains_init,
            assignment_map={},
            score=initial_score,
        )
        best = _Best(score=initial_score, assignments={})
        budget = {"nodes": 0}

        self._search(frozenset(self._incident_map.keys()), state, best, budget)

        if budget["nodes"] >= self._cfg.max_backtrack_nodes:
            logger.warning(
                "Allocator hit max_backtrack_nodes=%d; returning best-so-far",
                self._cfg.max_backtrack_nodes,
            )

        assignments = sorted(
            best.assignments.values(),
            key=lambda a: (a.start_time, a.responder_id, a.incident_id),
        )
        assigned_ids = {a.incident_id for a in assignments}
        unassigned = sorted(
            iid for iid in self._incident_map if iid not in assigned_ids
        )

        return AllocationResult(
            assignments=assignments,
            unassigned_incident_ids=unassigned,
            objective_value=best.score,
        )

    def _score_initial_chain(self, chain: Sequence[Activity]) -> float:
        return sum(
            _score_assignment(a, self._score_map[a.incident_id], self._cfg)
            for a in chain
            if isinstance(a, Assignment)
        )

    @property
    def last_trace_picks(self) -> list[str]:
        """Diagnostic: order of MRV variable picks in the last ``allocate``."""
        return list(self._trace_picks)

    @property
    def last_trace_domains(self) -> list[list[str]]:
        """Diagnostic: responder-id order for each MRV pick in the last call."""
        return [list(d) for d in self._trace_domains]

    # -- search ------------------------------------------------------------

    def _search(
        self,
        unassigned_ids: frozenset[str],
        state: _SearchState,
        best: _Best,
        budget: dict[str, int],
    ) -> None:
        budget["nodes"] += 1
        if budget["nodes"] > self._cfg.max_backtrack_nodes:
            return

        if state.score > best.score + 1e-9:
            best.score = state.score
            best.assignments = dict(state.assignment_map)

        if not unassigned_ids:
            return

        upper_bound = state.score + sum(
            self._cfg.priority_weights[self._incident_map[iid].priority]
            for iid in unassigned_ids
        )
        if upper_bound <= best.score + 1e-9:
            return

        var, domain = self._pick_mrv(unassigned_ids, state)
        remaining_after = unassigned_ids - {var.incident_id}

        self._trace_picks.append(var.incident_id)
        self._trace_domains.append([r.responder_id for r in domain])

        if not domain:
            self._search(remaining_after, state, best, budget)
            return

        ordered = self._order_lcv(var, domain, remaining_after, state)

        for responder in ordered:
            assignment = self._compute_cached(
                responder, state.chains[responder.responder_id], var
            )
            if assignment is None:
                continue
            delta = self._score(assignment, var)
            state.chains[responder.responder_id].append(assignment)
            state.assignment_map[var.incident_id] = assignment
            state.score += delta
            self._search(remaining_after, state, best, budget)
            state.score -= delta
            del state.assignment_map[var.incident_id]
            state.chains[responder.responder_id].pop()

        # Branch: leave var unassigned.
        self._search(remaining_after, state, best, budget)

    # -- MRV ---------------------------------------------------------------

    def _pick_mrv(
        self, unassigned_ids: frozenset[str], state: _SearchState
    ) -> tuple[Incident, list[Responder]]:
        best_var: Incident | None = None
        best_domain: list[Responder] | None = None
        for iid in sorted(unassigned_ids):
            inc = self._incident_map[iid]
            candidates = self._eligible_responders(
                inc.required_capabilities
            )
            domain = [
                r for r in candidates
                if self._compute_cached(
                    r, state.chains[r.responder_id], inc
                ) is not None
            ]
            new_w = self._cfg.priority_weights[inc.priority]
            old_w = (
                self._cfg.priority_weights[best_var.priority]
                if best_var is not None else None
            )
            if (
                best_var is None
                or len(domain) < len(best_domain or [])
                or (len(domain) == len(best_domain or []) and new_w > old_w)
            ):
                best_var = inc
                best_domain = domain
                if not domain:
                    break
        assert best_var is not None and best_domain is not None
        return best_var, best_domain

    # -- LCV ---------------------------------------------------------------

    def _order_lcv(
        self,
        var: Incident,
        domain: list[Responder],
        remaining_ids: frozenset[str],
        state: _SearchState,
    ) -> list[Responder]:
        if not domain:
            return []
        if len(domain) * len(remaining_ids) <= self._cfg.lcv_simulation_budget:
            return self._order_lcv_strict(var, domain, remaining_ids, state)
        return self._order_travel_time(var, domain, state)

    def _order_travel_time(
        self,
        var: Incident,
        domain: list[Responder],
        state: _SearchState,
    ) -> list[Responder]:
        ranked = []
        for r in domain:
            chain = state.chains[r.responder_id]
            pos = (
                r.start_location if not chain
                else chain[-1].route.path[-1]
            )
            route = self._cached_route(pos, var.location)
            travel = route.total_time if route is not None else float("inf")
            ranked.append((travel, r.responder_id, r))
        ranked.sort()
        return [r for _, _, r in ranked]

    def _order_lcv_strict(
        self,
        var: Incident,
        domain: list[Responder],
        remaining_ids: frozenset[str],
        state: _SearchState,
    ) -> list[Responder]:
        kills: dict[str, float] = {}
        for r in domain:
            rid = r.responder_id
            trial = self._compute_cached(r, state.chains[rid], var)
            if trial is None:
                kills[rid] = float("inf")
                continue
            trial_chain = state.chains[rid] + [trial]
            kill_score = 0.0
            for other_id in remaining_ids:
                other = self._incident_map[other_id]
                before = self._compute_cached(r, state.chains[rid], other)
                if before is None:
                    continue
                after = self._compute_cached(r, trial_chain, other)
                if after is not None:
                    continue
                other_candidates = self._eligible_responders(
                    other.required_capabilities
                )
                still_ok = False
                for other_r in other_candidates:
                    if other_r.responder_id == rid:
                        continue
                    if self._compute_cached(
                        other_r, state.chains[other_r.responder_id], other
                    ) is not None:
                        still_ok = True
                        break
                if not still_ok:
                    kill_score += self._cfg.priority_weights[other.priority]
            kills[rid] = kill_score
        return sorted(domain, key=lambda r: (kills[r.responder_id], r.responder_id))

    # -- per-assignment helpers -------------------------------------------

    def _cached_route(self, src: str, dst: str) -> Route | None:
        key = (src, dst)
        if key not in self._route_cache:
            self._route_cache[key] = self._router.route(src, dst, self._cost)
        return self._route_cache[key]

    def _compute_cached(
        self,
        responder: Responder,
        chain: list[Activity],
        incident: Incident,
    ) -> Assignment | None:
        pos = responder.start_location if not chain else chain[-1].route.path[-1]
        route = self._cached_route(pos, incident.location)
        if route is None:
            return None
        ready = (
            max(responder.time_until_available, 0.0) if not chain
            else chain[-1].end_time
        )
        candidate = max(ready, incident.timestamp, self._now)
        start = earliest_on_duty_start(
            responder,
            candidate,
            route.total_time + incident.time_required,
            require_completion=self._cfg.require_shift_completion,
        )
        if start is None:
            return None
        arrival = start + route.total_time
        busy = arrival + incident.time_required
        return Assignment(
            responder_id=responder.responder_id,
            incident_id=incident.incident_id,
            route=route,
            start_time=start,
            arrival_time=arrival,
            busy_until=busy,
        )
    #
    # def _score(self, assignment: Assignment, incident: Incident) -> float:
    #     base = self._cfg.priority_weights[incident.priority]
    #     lateness = max(0.0, assignment.arrival_time - incident.deadline)
    #     if lateness == 0.0:
    #         adjusted = base
    #     else:
    #         adjusted = max(
    #             self._cfg.assign_score_floor,
    #             base - self._cfg.late_arrival_penalty * lateness,
    #         )
    #     response_time = max(0.0, assignment.arrival_time - incident.timestamp)
    #     return adjusted - self._cfg.response_time_weight * response_time
    def _score(self, assignment: Assignment, incident: Incident) -> float:
        return _score_assignment(assignment, incident, self._cfg)

# ---------------------------------------------------------------------------
# Greedy baseline (for the report's comparison section)
# ---------------------------------------------------------------------------

def greedy_allocate(
    scenario: Scenario,
    known_incidents: Sequence[Incident],
    cost: EdgeCostModel,
    router: Router,
    cfg: AllocationConfig | None = None,
    *,
    now: float = 0.0,
    initial_chains: dict[str, Sequence[Activity]] | None = None,
    incident_universe: Sequence[Incident] | None = None,
) -> AllocationResult:
    """Priority-sorted greedy dispatcher; no backtracking.

    Algorithm
    ---------
    1. Sort incidents by ``(−priority_weight, deadline, timestamp, id)``.
    2. For each incident in order, evaluate every capable responder that can
       physically reach it (chained from that responder's current position),
       and pick the one with the smallest ``arrival_time``.
       Ties broken by ``responder_id``.
    3. Commit. No undo, no backtracking, no dropping decisions:
       if any feasible responder exists, the incident is assigned.

    Why this is a *baseline*
    ------------------------
    Greedy optimises a **local proxy** (arrival time on the first assignment)
    without considering cascade effects. It cannot:
      * pick a more constrained incident first to preserve a scarce responder,
      * prefer a slightly slower responder to keep a fast one free,
      * drop an incident to raise the aggregate objective.

    Stage 9's CSP explores those trade-offs via MRV + LCV + branch-and-bound.
    The report compares the two on adversarial scenarios.

    Interface
    ---------
    Identical to ``ConstraintAllocator.allocate`` — same signature (excluding
    ``self``), same return type, same ``AllocationResult``. This makes A/B
    comparison in ``run.py --allocator {csp,greedy}`` trivial.

    ``AllocationConfig.lcv_simulation_budget`` is ignored (greedy does no
    lookahead). All other config fields are honoured (priority weights,
    penalties, floor, response-time weight).
    """
    cfg = cfg or AllocationConfig()

    eligible_cache: dict[frozenset[str], list[Responder]] = {}

    def eligible(required: frozenset[str]) -> list[Responder]:
        cached = eligible_cache.get(required)
        if cached is None:
            cached = [
                r for r in scenario.responders
                if required <= r.capabilities
            ]
            eligible_cache[required] = cached
        return cached

    incident_map_all = {
        i.incident_id: i
        for i in (
            list(incident_universe)
            if incident_universe is not None
            else list(scenario.incidents)
        )
    }
    incident_map_all.update({i.incident_id: i for i in scenario.incidents})
    if initial_chains is None:
        chains: dict[str, list[Activity]] = {
            r.responder_id: [] for r in scenario.responders
        }
        initial_score = 0.0
    else:
        chains = {rid: list(chain) for rid, chain in initial_chains.items()}
        for r in scenario.responders:
            chains.setdefault(r.responder_id, [])
        unknown = set(chains) - {
            r.responder_id for r in scenario.responders
        }
        if unknown:
            raise ValueError(
                f"initial_chains contains unknown responders: {unknown}"
            )
        initial_score = sum(
            _score_assignment(a, incident_map_all[a.incident_id], cfg)
            for chain in chains.values()
            for a in chain
            if isinstance(a, Assignment)
        )

    if not known_incidents:
        return AllocationResult(
            assignments=[],
            unassigned_incident_ids=[],
            objective_value=initial_score,
        )

    ordered = sorted(
        known_incidents,
        key=lambda i: (
            -cfg.priority_weights[i.priority],
            i.deadline,
            i.timestamp,
            i.incident_id,
        ),
    )

    assignment_map: dict[str, Assignment] = {}
    unassigned: list[str] = []
    objective = initial_score

    for inc in ordered:
        best_assignment: Assignment | None = None
        best_key: tuple[float, str] | None = None

        for r in eligible(inc.required_capabilities):
            trial = compute_transit(
                r,
                chains[r.responder_id],
                inc,
                router,
                cost,
                now=now,
                require_shift_completion=cfg.require_shift_completion,
            )
            if trial is None:
                continue
            key = (trial.arrival_time, r.responder_id)
            if best_key is None or key < best_key:
                best_key = key
                best_assignment = trial

        if best_assignment is None:
            unassigned.append(inc.incident_id)
            continue

        chains[best_assignment.responder_id].append(best_assignment)
        assignment_map[inc.incident_id] = best_assignment
        objective += _score_assignment(best_assignment, inc, cfg)

    assignments = sorted(
        assignment_map.values(),
        key=lambda a: (a.start_time, a.responder_id, a.incident_id),
    )
    return AllocationResult(
        assignments=assignments,
        unassigned_incident_ids=sorted(unassigned),
        objective_value=objective,
    )

# ---------------------------------------------------------------------------
# Adapter for SimulationEngine
# ---------------------------------------------------------------------------

class GreedyAllocator:
    """Adapter: exposes greedy_allocate with the allocator interface used by
    :class:`src.simulation.engine.SimulationEngine`.

    The engine calls ``allocator.allocate(pending, now=..., initial_chains=...)``
    — this class bridges that to :func:`greedy_allocate`.
    """

    __slots__ = ("_scenario", "_cost", "_router", "_cfg")

    def __init__(
        self,
        scenario: Scenario,
        cost: EdgeCostModel,
        router: Router,
        cfg: AllocationConfig | None = None,
    ) -> None:
        self._scenario = scenario
        self._cost = cost
        self._router = router
        self._cfg = cfg

    def allocate(
        self,
        known_incidents: Sequence[Incident],
        *,
        now: float = 0.0,
        initial_chains: dict[str, Sequence[Activity]] | None = None,
        incident_universe: Sequence[Incident] | None = None,
    ) -> AllocationResult:
        return greedy_allocate(
            self._scenario,
            known_incidents,
            self._cost,
            self._router,
            self._cfg,
            now=now,
            initial_chains=initial_chains,
            incident_universe=incident_universe,
        )