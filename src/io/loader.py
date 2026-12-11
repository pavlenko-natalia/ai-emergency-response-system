"""Load a scenario folder into a fully-typed :class:`Scenario`.

Validation strategy
-------------------
* Every missing file, field, or malformed row raises :class:`DataError`
  with the file path and a human-readable reason.
* Probability tables are checked to sum to ``1.0 ± 1e-6`` per row.
* Every probability table is checked to cover every enum member on every
  axis (so later stages can index without ``KeyError``).
* Duplicate directed edges in ``city_graph.json`` raise ``DataError``.
* Duplicate ``observation_nr`` within a road raises ``DataError``.

Semantic checks that belong downstream (referential integrity between
graph and incidents/responders, impassable edges, weather disagreement)
are deliberately **not** performed by :func:`load_scenario` — use
:func:`build_scenario` for referential integrity, Stage 4 (Bayes) for
weather aggregation, and Stage 6 for impassable edges.
"""
from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Any

from src.domain.entities import (
    Availability,
    Incident,
    Node,
    Priority,
    ReportSource,
    Responder,
    Road,
    RoadReport,
    RoadStatus,
    ShiftInterval,
    TrafficState,
    Weather,
)
from src.domain.graph import Graph
from src.domain.scenario import (
    HMMParameters,
    RoadProbabilityTables,
    Scenario,
)

logger = logging.getLogger(__name__)

_PROB_TOLERANCE = 1e-6


class DataError(Exception):
    """Raised when a scenario file is missing, malformed, or inconsistent."""


# ---------------------------------------------------------------------------
# Low-level file I/O
# ---------------------------------------------------------------------------

def _open_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as fh:
            return json.load(fh)
    except FileNotFoundError as e:
        raise DataError(f"missing file: {path}") from e
    except json.JSONDecodeError as e:
        raise DataError(f"invalid JSON in {path}: {e}") from e


def _open_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))
    except FileNotFoundError as e:
        raise DataError(f"missing file: {path}") from e


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------

def _require(row: Mapping[str, Any], key: str, *, source: str) -> str:
    """Return the stripped value at ``key`` or raise ``DataError``.

    Generator rows carry native integers/floats while CSV rows carry strings;
    both are normalised here so the same parser serves both feeds.
    """
    value = row.get(key)
    if value is None:
        raise DataError(f"{source}: missing required field {key!r}")
    text = str(value).strip()
    if not text:
        raise DataError(f"{source}: missing required field {key!r}")
    return text


def _check_row_sums(row: Mapping[Any, float], *, source: str) -> None:
    total = sum(row.values())
    if abs(total - 1.0) > _PROB_TOLERANCE:
        raise DataError(
            f"{source}: probabilities sum to {total!r}, "
            f"expected 1.0 ± {_PROB_TOLERANCE}"
        )


def _require_full_coverage(
    keys: Iterable[Any], enum_cls: type[Enum], *, source: str
) -> None:
    missing = set(enum_cls) - set(keys)
    if missing:
        names = sorted(m.value for m in missing)  # type: ignore[attr-defined]
        raise DataError(f"{source}: missing entries for {names}")


# ---------------------------------------------------------------------------
# city_graph.json
# ---------------------------------------------------------------------------

def load_city_graph(path: Path) -> tuple[list[Node], list[Road]]:
    """Parse ``city_graph.json`` into ``(nodes, roads)``.

    Roads are directed; bidirectional streets appear as two mirrored entries.
    Duplicate ``(from, to)`` pairs raise ``DataError`` (data bug, not
    something to silently deduplicate).
    """
    data = _open_json(path)
    if not isinstance(data, dict) or "nodes" not in data or "roads" not in data:
        raise DataError(f"{path}: expected top-level keys 'nodes' and 'roads'")

    nodes: list[Node] = []
    for raw in data["nodes"]:
        try:
            nodes.append(
                Node(
                    id=str(raw["id"]),
                    name=str(raw["name"]),
                    x=float(raw["x"]),
                    y=float(raw["y"]),
                    type=str(raw["type"]),
                )
            )
        except (KeyError, TypeError, ValueError) as e:
            raise DataError(f"{path}: invalid node {raw!r}: {e}") from e

    roads: list[Road] = []
    seen: set[tuple[str, str]] = set()
    for raw in data["roads"]:
        try:
            src, dst = str(raw["from"]), str(raw["to"])
        except KeyError as e:
            raise DataError(f"{path}: road missing 'from'/'to': {raw!r}") from e
        if (src, dst) in seen:
            raise DataError(f"{path}: duplicate edge ({src!r}, {dst!r})")
        seen.add((src, dst))
        try:
            roads.append(
                Road(
                    src=src,
                    dst=dst,
                    distance=float(raw["distance"]),
                    speed=float(raw["speed"]),
                    road_type=str(raw["road_type"]),
                )
            )
        except (KeyError, TypeError, ValueError) as e:
            raise DataError(f"{path}: invalid road ({src!r},{dst!r}): {e}") from e

    return nodes, roads


# ---------------------------------------------------------------------------
# responders.csv
# ---------------------------------------------------------------------------

def load_responders(path: Path) -> list[Responder]:
    rows = _open_csv(path)
    responders: list[Responder] = []
    for idx, row in enumerate(rows, start=2):  # 1-based, row 1 = header
        src = f"{path}:line{idx}"
        caps_field = _require(row, "capabilities", source=src)
        capabilities = frozenset(
            c.strip() for c in caps_field.split(";") if c.strip()
        )
        if not capabilities:
            logger.warning("%s: responder has no capabilities", src)
        try:
            responders.append(
                Responder(
                    responder_id=_require(row, "responder_id", source=src),
                    type=_require(row, "type", source=src),
                    start_location=_require(row, "start_location", source=src),
                    capabilities=capabilities,
                    availability=Availability(_require(row, "availability", source=src)),
                    time_until_available=float(
                        _require(row, "time_until_available", source=src)
                    ),
                )
            )
        except (ValueError, TypeError) as e:
            raise DataError(f"{src}: {e}") from e
    return responders


# ---------------------------------------------------------------------------
# shifts.csv
# ---------------------------------------------------------------------------

def load_shifts(path: Path) -> dict[str, tuple[ShiftInterval, ...]]:
    """Parse ``shifts.csv`` into ordered, non-overlapping duty intervals.

    The file is optional for legacy scenarios; missing duty windows mean
    unrestricted availability.  Unknown responder ids are rejected later by
    :func:`load_scenario` once the responder roster is known.
    """
    rows = _open_csv(path)
    grouped: dict[str, list[ShiftInterval]] = {}
    for idx, row in enumerate(rows, start=2):
        src = f"{path}:line{idx}"
        try:
            responder_id = _require(row, "responder_id", source=src)
            interval = ShiftInterval(
                start=float(_require(row, "shift_start", source=src)),
                end=float(_require(row, "shift_end", source=src)),
            )
        except (ValueError, TypeError) as e:
            raise DataError(f"{src}: {e}") from e
        grouped.setdefault(responder_id, []).append(interval)

    result: dict[str, tuple[ShiftInterval, ...]] = {}
    for responder_id, intervals in grouped.items():
        ordered = tuple(sorted(intervals, key=lambda s: (s.start, s.end)))
        for previous, current in zip(ordered, ordered[1:]):
            if current.start < previous.end:
                raise DataError(
                    f"{path}: overlapping shifts for {responder_id!r}: "
                    f"{previous.start}-{previous.end} and "
                    f"{current.start}-{current.end}"
                )
        result[responder_id] = ordered
    return result


def _attach_shifts(
    responders: list[Responder],
    shifts: dict[str, tuple[ShiftInterval, ...]],
) -> list[Responder]:
    known = {r.responder_id for r in responders}
    unknown = sorted(set(shifts) - known)
    if unknown:
        raise DataError(
            f"shifts.csv references unknown responder ids: {unknown}"
        )
    return [
        replace(
            responder,
            shift_intervals=shifts.get(responder.responder_id, ()),
        )
        for responder in responders
    ]


# ---------------------------------------------------------------------------
# incidents.csv
# ---------------------------------------------------------------------------

def incident_from_row(
    row: Mapping[str, Any], *, source: str = "incident row"
) -> Incident:
    """Construct one :class:`Incident` from a CSV or generator-style row."""
    try:
        return Incident(
            incident_id=_require(row, "incident_id", source=source),
            location=_require(row, "location", source=source),
            priority=Priority(_require(row, "priority", source=source)),
            deadline=float(_require(row, "deadline", source=source)),
            required_capability=_require(
                row, "required_capability", source=source
            ),
            timestamp=float(_require(row, "timestamp", source=source)),
            time_required=float(_require(row, "time_required", source=source)),
        )
    except (ValueError, TypeError) as e:
        raise DataError(f"{source}: {e}") from e


def load_incidents(path: Path) -> list[Incident]:
    rows = _open_csv(path)
    return [
        incident_from_row(row, source=f"{path}:line{idx}")
        for idx, row in enumerate(rows, start=2)
    ]


# ---------------------------------------------------------------------------
# road_reports.csv
# ---------------------------------------------------------------------------

def load_road_reports(path: Path) -> list[RoadReport]:
    """Parse every road report, preserving file order."""
    rows = _open_csv(path)
    reports: list[RoadReport] = []
    for idx, row in enumerate(rows, start=2):
        src = f"{path}:line{idx}"
        try:
            reports.append(
                RoadReport(
                    src=_require(row, "from", source=src),
                    dst=_require(row, "to", source=src),
                    weather=Weather(_require(row, "weather", source=src)),
                    source=ReportSource(_require(row, "source", source=src)),
                    reported_status=RoadStatus(
                        _require(row, "reported_status", source=src)
                    ),
                )
            )
        except (ValueError, TypeError) as e:
            raise DataError(f"{src}: {e}") from e
    return reports


# ---------------------------------------------------------------------------
# road_probabilities.json
# ---------------------------------------------------------------------------

def load_road_probabilities(path: Path) -> RoadProbabilityTables:
    data = _open_json(path)
    try:
        weather_prior: dict[Weather, float] = {
            Weather(k): float(v) for k, v in data["weather_prior"].items()
        }
        _require_full_coverage(weather_prior.keys(), Weather, source=f"{path}:weather_prior")
        _check_row_sums(weather_prior, source=f"{path}:weather_prior")

        status_given_weather: dict[Weather, dict[RoadStatus, float]] = {
            Weather(w): {RoadStatus(s): float(p) for s, p in row.items()}
            for w, row in data["road_status_given_weather"].items()
        }
        _require_full_coverage(
            status_given_weather.keys(), Weather,
            source=f"{path}:road_status_given_weather",
        )
        for w, row in status_given_weather.items():
            _require_full_coverage(
                row.keys(), RoadStatus,
                source=f"{path}:road_status_given_weather[{w.value}]",
            )
            _check_row_sums(row, source=f"{path}:road_status_given_weather[{w.value}]")

        def _parse_report_table(name: str) -> dict[RoadStatus, dict[RoadStatus, float]]:
            table: dict[RoadStatus, dict[RoadStatus, float]] = {
                RoadStatus(true): {
                    RoadStatus(rep): float(p) for rep, p in row.items()
                }
                for true, row in data[name].items()
            }
            _require_full_coverage(table.keys(), RoadStatus, source=f"{path}:{name}")
            for true, row in table.items():
                _require_full_coverage(
                    row.keys(), RoadStatus, source=f"{path}:{name}[{true.value}]"
                )
                _check_row_sums(row, source=f"{path}:{name}[{true.value}]")
            return table

        return RoadProbabilityTables(
            weather_prior=weather_prior,
            status_given_weather=status_given_weather,
            citizen=_parse_report_table("citizen_report"),
            police=_parse_report_table("police_report"),
            sensor=_parse_report_table("sensor_report"),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise DataError(f"{path}: invalid road probabilities: {e}") from e


# ---------------------------------------------------------------------------
# observed_traffic.csv
# ---------------------------------------------------------------------------

def load_observed_traffic(path: Path) -> dict[tuple[str, str], list[TrafficState]]:
    """Parse historical traffic observations into per-road HMM sequences.

    ``observation_nr`` is a **per-road sequence index**, not a timestamp.
    Rows are grouped by ``(from, to)`` and each group is sorted by
    ``observation_nr`` ascending. Duplicates within a road raise ``DataError``.
    """
    rows = _open_csv(path)
    grouped: dict[tuple[str, str], list[tuple[int, TrafficState]]] = {}
    for idx, row in enumerate(rows, start=2):
        src = f"{path}:line{idx}"
        try:
            key = (
                _require(row, "from", source=src),
                _require(row, "to", source=src),
            )
            seq_nr = int(_require(row, "observation_nr", source=src))
            state = TrafficState(_require(row, "traffic_observation", source=src))
        except (ValueError, TypeError) as e:
            raise DataError(f"{src}: {e}") from e
        grouped.setdefault(key, []).append((seq_nr, state))

    result: dict[tuple[str, str], list[TrafficState]] = {}
    for key, seq in grouped.items():
        seq.sort(key=lambda pair: pair[0])
        indices = [i for i, _ in seq]
        if len(set(indices)) != len(indices):
            raise DataError(f"{path}: duplicate observation_nr within road {key}")
        result[key] = [state for _, state in seq]
    return result


# ---------------------------------------------------------------------------
# traffic_probabilities.json
# ---------------------------------------------------------------------------

def load_traffic_probabilities(path: Path) -> HMMParameters:
    data = _open_json(path)
    try:
        initial: dict[TrafficState, float] = {
            TrafficState(k): float(v) for k, v in data["initial"].items()
        }
        _require_full_coverage(initial.keys(), TrafficState, source=f"{path}:initial")
        _check_row_sums(initial, source=f"{path}:initial")

        def _parse_matrix(name: str) -> dict[TrafficState, dict[TrafficState, float]]:
            table: dict[TrafficState, dict[TrafficState, float]] = {
                TrafficState(src): {
                    TrafficState(dst): float(p) for dst, p in row.items()
                }
                for src, row in data[name].items()
            }
            _require_full_coverage(
                table.keys(), TrafficState, source=f"{path}:{name}"
            )
            for src, row in table.items():
                _require_full_coverage(
                    row.keys(), TrafficState, source=f"{path}:{name}[{src.value}]"
                )
                _check_row_sums(row, source=f"{path}:{name}[{src.value}]")
            return table

        return HMMParameters(
            initial=initial,
            transition=_parse_matrix("transition"),
            emission=_parse_matrix("emission"),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise DataError(f"{path}: invalid traffic probabilities: {e}") from e


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def load_scenario(
    scenario_dir: Path, *, require_incidents: bool = True
) -> Scenario:
    """Load every file in ``scenario_dir`` and assemble a :class:`Scenario`.

    Builds the :class:`Graph` from the parsed nodes and roads, but does **not**
    validate referential integrity — use :func:`build_scenario` for that.

    ``shifts.csv`` is optional: when absent, responders keep unrestricted
    duty (A1 behaviour).  ``require_incidents=False`` is used by generator
    mode: it never loads incident rows, even if a file happens to exist, so
    the simulator can only see incidents released through its feed.
    """
    scenario_dir = Path(scenario_dir)
    if not scenario_dir.is_dir():
        raise DataError(f"not a directory: {scenario_dir}")

    nodes, roads = load_city_graph(scenario_dir / "city_graph.json")
    responders = load_responders(scenario_dir / "responders.csv")
    shifts_path = scenario_dir / "shifts.csv"
    if shifts_path.is_file():
        responders = _attach_shifts(responders, load_shifts(shifts_path))

    incidents = (
        load_incidents(scenario_dir / "incidents.csv")
        if require_incidents
        else []
    )

    return Scenario(
        nodes=nodes,
        roads=roads,
        responders=responders,
        incidents=incidents,
        road_reports=load_road_reports(scenario_dir / "road_reports.csv"),
        observed_traffic=load_observed_traffic(scenario_dir / "observed_traffic.csv"),
        road_cpt=load_road_probabilities(scenario_dir / "road_probabilities.json"),
        hmm=load_traffic_probabilities(scenario_dir / "traffic_probabilities.json"),
        graph=Graph(nodes, roads),
    )


def build_scenario(
    scenario_dir: Path, *, require_incidents: bool = True
) -> Scenario:
    """Load a scenario and validate referential integrity.

    Hard errors (raise :class:`DataError`):

    * :meth:`Graph.validate` reports a topology problem,
    * an incident references an unknown location,
    * a responder references an unknown start location.

    Soft warnings (logged, **not** raised):

    * a road report references an unknown directed edge,
    * an observation stream references an unknown directed edge.

    Reports and observations about unknown edges are tolerated because the
    assignment-provided data is not guaranteed to be self-consistent — the
    shipped ``tiny`` fixture, for example, contains road reports for an
    ``N2↔N4`` edge that does not appear in ``city_graph.json``. Downstream
    stages (Bayes in Stage 4, HMM in Stage 5) already skip evidence for
    edges that are not in the graph, so a warning suffices. Structural
    problems (unknown incident / responder locations) still fail fast, because
    the system cannot route to or from a node it does not know.
    """
    scenario = load_scenario(
        scenario_dir, require_incidents=require_incidents
    )
    problems: list[str] = list(scenario.graph.validate())

    for inc in scenario.incidents:
        if not scenario.graph.has_node(inc.location):
            problems.append(
                f"incident {inc.incident_id!r} at unknown location {inc.location!r}"
            )

    for resp in scenario.responders:
        if not scenario.graph.has_node(resp.start_location):
            problems.append(
                f"responder {resp.responder_id!r} at unknown location "
                f"{resp.start_location!r}"
            )

    # --- soft checks: warnings only --------------------------------------
    unknown_edges: set[tuple[str, str]] = set()
    for rep in scenario.road_reports:
        if scenario.graph.road(rep.src, rep.dst) is None:
            unknown_edges.add((rep.src, rep.dst))
    for src, dst in unknown_edges:
        logger.warning(
            "road reports reference unknown edge (%r, %r); those rows will be "
            "ignored by Bayesian inference",
            src, dst,
        )

    unknown_traffic_edges: set[tuple[str, str]] = set()
    for src, dst in scenario.observed_traffic:
        if scenario.graph.road(src, dst) is None:
            unknown_traffic_edges.add((src, dst))
    for src, dst in unknown_traffic_edges:
        logger.warning(
            "traffic observations reference unknown edge (%r, %r); those "
            "rows will be ignored by HMM inference",
            src, dst,
        )
    # ---------------------------------------------------------------------

    if problems:
        joined = "\n  ".join(problems)
        raise DataError(f"scenario validation failed:\n  {joined}")

    return scenario