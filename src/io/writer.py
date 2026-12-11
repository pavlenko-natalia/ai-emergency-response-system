"""Serialise plans and statistics to the formats required by the assignment.

**plan.json** — a JSON array of assignments, exactly the four fields
required by the assignment (no ``busy_until``, no ``route.total_time``).
Sorted by ``(start_time, responder_id, incident_id)`` for determinism.

**statistics.txt** — the four-line summary required by the assignment,
followed by a ``--- details ---`` block that documents time units,
completed / in-progress / unhandled breakdown, and both deadline
percentages (completed-only and all-incidents). The details block is
self-documenting so a reader can audit the numbers without reading the
code.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.domain.entities import Incident
from src.domain.scenario import Scenario
from src.planning.repositioning import Repositioning
from src.planning.schedule import Assignment
from src.simulation.engine import SimulationResult, TimelineEvent
from src.config import TIME_EPSILON


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Statistics dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Statistics:
    """Computed statistics for one :class:`SimulationResult`.

    All times in seconds. All percentages in ``[0, 100]``.
    """

    incidents_handled: int
    responders_used: int
    average_response_time_s: float
    deadlines_met_completed_pct: float   # on_time / completed
    deadlines_met_all_pct: float         # on_time / |scenario.incidents|
    deadlines_met_revealed_pct: float    # on_time / (|scenario.incidents| - never_revealed)  ← NEW
    incidents_in_scenario: int
    incidents_in_progress: int
    incidents_unhandled: int
    incidents_never_revealed: int
    on_time_completed: int
    completed_ids: tuple[str, ...]
    in_progress_ids: tuple[str, ...]
    unhandled_ids: tuple[str, ...]
    never_revealed_ids: tuple[str, ...]
    # A2 details
    incidents_revealed: int
    multi_skill_incidents: int
    multi_skill_handled: int
    responders_with_shifts: int
    off_duty_assignments: int
    shift_completion_overruns: int
    repositioning_moves: int
    responders_repositioned: int
    total_move_time_s: float
    average_move_time_s: float


# ---------------------------------------------------------------------------
# plan.json
# ---------------------------------------------------------------------------

def write_plan(plan: Sequence[Assignment], out_dir: Path) -> Path:
    """Write ``plan.json`` to ``out_dir``; return the written path.

    Assignments sorted by ``(start_time, responder_id, incident_id)`` for
    byte-for-byte reproducibility. Each entry contains exactly the four
    fields required by the assignment: ``responder_id``, ``incident_id``,
    ``route`` (list of node ids), ``start_time``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "plan.json"

    ordered = sorted(
        plan, key=lambda a: (a.start_time, a.responder_id, a.incident_id)
    )
    payload = [
        {
            "responder_id": a.responder_id,
            "incident_id": a.incident_id,
            "route": list(a.route.path),
            "start_time": a.start_time,
        }
        for a in ordered
    ]
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    logger.info("wrote %d assignments to %s", len(payload), out_path)
    return out_path


def write_repositionings(
    repositionings: Sequence[Repositioning], out_dir: Path
) -> Path:
    """Write ``repositioning.json`` (the move audit trail).

    ``plan.json`` remains assignment-only; this file records every idle move
    so a reviewer can reconstruct why a responder waited at a staging node.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "repositioning.json"

    ordered = sorted(
        repositionings,
        key=lambda m: (m.start_time, m.responder_id, m.target_node),
    )
    payload = [
        {
            "responder_id": m.responder_id,
            "target_node": m.target_node,
            "district": m.district,
            "route": list(m.route.path),
            "start_time": m.start_time,
            "arrival_time": m.arrival_time,
            "reason": m.reason,
            "predicted_value": m.predicted_value,
        }
        for m in ordered
    ]
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    logger.info("wrote %d repositioning moves to %s", len(payload), out_path)
    return out_path


# ---------------------------------------------------------------------------
# statistics.txt
# ---------------------------------------------------------------------------

def compute_statistics(
    result: SimulationResult,
    scenario: Scenario,
    *,
    incidents: Sequence[Incident] | None = None,
) -> Statistics:
    """Compute the assignment's required statistics.

    Definitions
    -----------
    * **incidents handled** — ``status == "completed"`` only. In-progress
      incidents at horizon are *not* counted (documented in the details
      block). Unhandled incidents are also excluded.
    * **responders used** — distinct ``responder_id`` values in
      ``result.final_plan``. A responder counts as "used" if it has at least
      one assignment (even an in-progress one).
    * **average response time** — mean of ``arrival_time − timestamp``
      over completed incidents. Denominator is ``#completed``.
      Zero if no completed incidents.
    * **deadlines met (completed only)** — ``#completed with arrival ≤
      deadline / #completed``. This is the primary metric.
    * **deadlines met (revealed within horizon)** — ``#completed with arrival ≤
      deadline / (|scenario.incidents| − #never_revealed)``. The fairest
      operational measure: never-revealed incidents had no chance to be
      served, so they should not count against coverage.

    Raises
    ------
    KeyError
        If ``result.final_plan`` references an incident or responder not
        present in ``scenario``. Callers must pass the same scenario the
        plan was built from — this is a programmer error, not a runtime
        condition.
    """
    incident_universe = scenario.incidents if incidents is None else incidents
    incidents_by_id = {i.incident_id: i for i in incident_universe}
    assignments_by_id = {a.incident_id: a for a in result.final_plan}

    completed_ids: list[str] = []
    in_progress_ids: list[str] = []
    unhandled_ids: list[str] = []
    never_revealed_ids: list[str] = []
    for iid, outcome in result.incident_outcomes.items():
        if outcome.status == "completed":
            completed_ids.append(iid)
        elif outcome.status == "in_progress":
            in_progress_ids.append(iid)
        elif outcome.status == "never_revealed":
            never_revealed_ids.append(iid)
        else:
            unhandled_ids.append(iid)

    response_times: list[float] = []
    on_time_completed = 0
    for iid in completed_ids:
        a = assignments_by_id[iid]
        inc = incidents_by_id[iid]
        response_times.append(a.arrival_time - inc.timestamp)
        if a.arrival_time <= inc.deadline + TIME_EPSILON:
            on_time_completed += 1

    n_completed = len(completed_ids)
    n_all = len(incident_universe)
    n_revealed = n_all - len(never_revealed_ids)

    responders_by_id = {r.responder_id: r for r in scenario.responders}
    multi_skill_ids = {
        inc.incident_id for inc in incident_universe
        if len(inc.required_capabilities) > 1
    }
    multi_skill_handled = sum(
        1 for iid in completed_ids if iid in multi_skill_ids
    )
    off_duty = 0
    overruns = 0
    for assignment in result.final_plan:
        responder = responders_by_id.get(assignment.responder_id)
        if responder is None or not responder.shift_intervals:
            continue
        if not responder.is_on_duty(assignment.start_time):
            off_duty += 1
            continue
        interval = next(
            s for s in responder.shift_intervals
            if s.contains(assignment.start_time)
        )
        if assignment.busy_until > interval.end + TIME_EPSILON:
            overruns += 1
    avg_response = (
        sum(response_times) / len(response_times) if response_times else 0.0
    )
    pct_completed = (on_time_completed / n_completed * 100.0) if n_completed else 0.0
    pct_all = (on_time_completed / n_all * 100.0) if n_all else 0.0
    pct_revealed = (on_time_completed / n_revealed * 100.0) if n_revealed else 0.0

    return Statistics(
        incidents_handled=n_completed,
        responders_used=len({a.responder_id for a in result.final_plan}),
        average_response_time_s=avg_response,
        deadlines_met_completed_pct=pct_completed,
        deadlines_met_all_pct=pct_all,
        deadlines_met_revealed_pct=pct_revealed,
        incidents_in_scenario=n_all,
        incidents_in_progress=len(in_progress_ids),
        incidents_unhandled=len(unhandled_ids),
        incidents_never_revealed=len(never_revealed_ids),
        on_time_completed=on_time_completed,
        completed_ids=tuple(sorted(completed_ids)),
        in_progress_ids=tuple(sorted(in_progress_ids)),
        unhandled_ids=tuple(sorted(unhandled_ids)),
        never_revealed_ids=tuple(sorted(never_revealed_ids)),
        incidents_revealed=n_revealed,
        multi_skill_incidents=len(multi_skill_ids),
        multi_skill_handled=multi_skill_handled,
        responders_with_shifts=sum(
            1 for r in scenario.responders if r.shift_intervals
        ),
        off_duty_assignments=off_duty,
        shift_completion_overruns=overruns,
        repositioning_moves=len(result.repositionings),
        responders_repositioned=len({
            move.responder_id for move in result.repositionings
        }),
        total_move_time_s=sum(
            move.arrival_time - move.start_time
            for move in result.repositionings
        ),
        average_move_time_s=(
            sum(
                move.arrival_time - move.start_time
                for move in result.repositionings
            ) / len(result.repositionings)
            if result.repositionings else 0.0
        ),
    )


def write_statistics(
    result: SimulationResult,
    scenario: Scenario,
    out_dir: Path,
    *,
    incidents: Sequence[Incident] | None = None,
) -> Path:
    """Write ``statistics.txt`` to ``out_dir``; return the written path.

    Format
    ------
    The first four lines match the assignment's example exactly::

        <N> incidents handled
        <M> responders used
        Average response time: <X.X> s
        Deadlines met: <Y.Y>%

    A blank line then ``--- details ---`` follows, with unit annotation,
    the completed / in-progress / unhandled breakdown, both deadline
    percentages, and the actual incident IDs of the unhandled / in-progress
    sets. This makes the file self-documenting: a reader can audit the
    summary numbers without reading the code.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "statistics.txt"

    stats = compute_statistics(result, scenario, incidents=incidents)

    lines: list[str] = []
    lines.append(f"{stats.incidents_handled} incidents handled")
    lines.append(f"{stats.responders_used} responders used")
    lines.append(
        f"Average response time: {stats.average_response_time_s:.1f} s"
    )
    # lines.append(
    #     f"Deadlines met: {stats.deadlines_met_completed_pct:.1f}%"
    # )
    lines.append(
        f"Deadlines met: "
        f"{stats.deadlines_met_revealed_pct:.1f}%"
    )
    lines.append("")
    lines.append("--- details ---")
    lines.append("Time unit: seconds")
    lines.append(f"Incidents in scenario: {stats.incidents_in_scenario}")
    lines.append(f"  Completed: {stats.incidents_handled}")
    lines.append(f"  In progress at horizon: {stats.incidents_in_progress}")
    lines.append(f"  Unhandled (revealed, unassignable): {stats.incidents_unhandled}")
    lines.append(f"  Never revealed before horizon: {stats.incidents_never_revealed}")
    lines.append(
        f"Deadline status (completed only): "
        f"{stats.on_time_completed}/{stats.incidents_handled} "
        f"({stats.deadlines_met_completed_pct:.1f}%)"
    )
    lines.append(
        f"Deadline status (all incidents): "
        f"{stats.on_time_completed}/{stats.incidents_in_scenario} "
        f"({stats.deadlines_met_all_pct:.1f}%)"
    )
    lines.append(
        f"Deadline status (revealed within horizon): "
        f"{stats.on_time_completed}/{stats.incidents_in_scenario - stats.incidents_never_revealed} "
        f"({stats.deadlines_met_revealed_pct:.1f}%)"
    )
    unhandled = stats.unhandled_ids
    lines.append(
        "Unhandled incident IDs: "
        + ("none" if not unhandled else ", ".join(unhandled))
    )
    if stats.in_progress_ids:
        lines.append(
            "In-progress incident IDs: " + ", ".join(stats.in_progress_ids)
        )
    if stats.never_revealed_ids:
        lines.append(
            "Never-revealed incident IDs: " + ", ".join(stats.never_revealed_ids)
        )
    lines.append(
        f"Multi-skill incidents (revealed): "
        f"{stats.multi_skill_handled}/{stats.multi_skill_incidents} handled"
    )
    lines.append(
        f"Responders with shifts: {stats.responders_with_shifts}"
    )
    lines.append(
        f"Off-duty assignment starts: {stats.off_duty_assignments}"
    )
    lines.append(
        f"Shift-completion overruns: {stats.shift_completion_overruns}"
    )
    lines.append(f"Repositioning moves: {stats.repositioning_moves}")
    lines.append(
        f"Responders repositioned: {stats.responders_repositioned}"
    )
    lines.append(
        f"Total repositioning time: {stats.total_move_time_s:.1f} s"
    )
    lines.append(
        f"Average move duration: {stats.average_move_time_s:.1f} s"
    )

    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")
    logger.info("wrote statistics to %s", out_path)
    return out_path

def write_timeline(
    timeline: Sequence[TimelineEvent], out_dir: Path
) -> Path:
    """Write ``timeline.txt`` to ``out_dir``; return the written path.

    The file is grouped by timestamp with ``--- t=X.XX ---`` headers so a
    reader can scan a specific decision point. Each line is a single event;
    kinds and semantics are documented in :class:`TimelineEvent` and in the
    module docstring of ``src.simulation.engine``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "timeline.txt"

    lines: list[str] = ["========== TIMELINE ==========", "All times in seconds.", ""]
    current_time: float | None = None
    for ev in timeline:
        if ev.time != current_time:
            if current_time is not None:
                lines.append("")
            lines.append(f"--- t={ev.time:.2f} ---")
            current_time = ev.time
        lines.append(_format_timeline_event(ev))

    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")
    logger.info("wrote %d timeline events to %s", len(timeline), out_path)
    return out_path


def _format_timeline_event(ev: TimelineEvent) -> str:
    if ev.kind == "incident_revealed":
        return (
            f"INCIDENT_REVEALED  {ev.incident_id:<5}  {ev.priority:<8}  "
            f"location={ev.location:<5}  deadline={ev.deadline:>9.2f}"
        )
    if ev.kind == "responder_free":
        return f"RESPONDER_FREE     {ev.responder_id}"
    if ev.kind == "shift_start":
        return f"SHIFT_START  {ev.responder_id}"
    if ev.kind == "reposition":
        return (
            f"REPOSITION  {ev.responder_id} -> district={ev.district} "
            f"node={ev.location} start={ev.start_time:>8.2f} "
            f"arrive={ev.arrival_time:>8.2f}"
        )
    if ev.kind == "reposition_arrived":
        return f"REPOSITION_ARRIVED  {ev.responder_id} node={ev.location}"
    if ev.kind == "commit":
        return (
            f"COMMIT   {ev.responder_id:<5} -> {ev.incident_id:<5}  "
            f"start={ev.start_time:>8.2f}  arrive={ev.arrival_time:>8.2f}  "
            f"{_on_time_str(ev.deadline_met)}"
        )
    if ev.kind in ("assign", "reassign"):
        label = "ASSIGN" if ev.kind == "assign" else "REASSIGN"
        route = " -> ".join(ev.route) if ev.route else ""
        return (
            f"{label:<9}{ev.responder_id:<5} -> {ev.incident_id:<5}  "
            f"start={ev.start_time:>8.2f}  arrive={ev.arrival_time:>8.2f}  "
            f"{_on_time_str(ev.deadline_met)}  route={route}"
        )
    if ev.kind == "drop":
        return (
            f"DROP     {ev.incident_id:<5}  "
            f"({ev.reason or 'candidate removed'})"
        )
    if ev.kind == "unassigned":
        return (
            f"UNASSIGNED  {ev.incident_id:<5}  "
            f"{ev.reason or 'no feasible responder'}  "
            f"location={ev.location or '?'}"
        )
    return f"{ev.kind.upper()}  {ev.incident_id or ''}"


def _on_time_str(met: bool | None) -> str:
    if met is None:
        return " " * 7
    return "on time" if met else "LATE   "