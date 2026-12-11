"""Incident release feeds for the simulation engine (A2).

The engine never reads future incident rows directly.  It polls an
:class:`IncidentFeed`, which is the only component allowed to know how
incidents are produced:

* :class:`StaticIncidentFeed` replays a fixed CSV scenario at the exact
  timestamps stored in the file (A1 behaviour).
* :class:`GeneratorIncidentFeed` wraps the supplied ``IncidentGenerator`` and
  calls ``release_until(t)`` on a fixed polling grid.  Only returned rows are
  planner inputs; seeds, internal state, and future rows stay private.

Both feeds expose the same two methods:

``poll(now)``
    Return the incidents released since the previous poll, exactly once.
``next_release_time(now)``
    Return the next time the engine should poll, or ``None`` when the feed is
    exhausted.
"""
from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from src.config import TIME_EPSILON
from src.domain.entities import Incident

DEFAULT_POLL_INTERVAL_S = 60.0
DEFAULT_GENERATOR_HORIZON_S = 43_200.0


@runtime_checkable
class IncidentFeed(Protocol):
    """Minimal release interface consumed by :class:`SimulationEngine`."""

    def poll(self, now: float) -> list[Incident]:
        """Return incidents released at or before ``now`` (each exactly once)."""
        ...

    def next_release_time(self, now: float) -> float | None:
        """Next time the engine should poll, or ``None`` when exhausted."""
        ...


class StaticIncidentFeed:
    """Replay a fixed incident list at its recorded timestamps."""

    def __init__(self, incidents: Sequence[Incident]) -> None:
        self._incidents = sorted(
            incidents, key=lambda i: (i.timestamp, i.incident_id)
        )
        self._index = 0

    def poll(self, now: float) -> list[Incident]:
        released: list[Incident] = []
        while self._index < len(self._incidents):
            incident = self._incidents[self._index]
            if incident.timestamp > now + TIME_EPSILON:
                break
            released.append(incident)
            self._index += 1
        return released

    def next_release_time(self, now: float) -> float | None:
        if self._index >= len(self._incidents):
            return None
        return max(self._incidents[self._index].timestamp, now)


class GeneratorIncidentFeed:
    """Poll the supplied A2 generator on a fixed 60-second grid.

    ``generator`` is injectable for unit tests.  In production it is loaded
    lazily from ``generator_dir`` so ordinary A1 runs never import the
    starter package.  The starter module uses an absolute ``demand_process``
    import, hence the temporary ``sys.path`` insertion.
    """

    def __init__(
        self,
        seed: int = 42,
        day: int = 0,
        split: str = "training",
        *,
        demand_scale: float = 1.0,
        poll_interval: float = DEFAULT_POLL_INTERVAL_S,
        horizon: float = DEFAULT_GENERATOR_HORIZON_S,
        generator_dir: str | Path | None = None,
        generator: object | None = None,
    ) -> None:
        if poll_interval <= 0:
            raise ValueError("poll_interval must be > 0")
        if horizon < 0:
            raise ValueError("horizon must be >= 0")
        self._poll_interval = float(poll_interval)
        self._horizon = float(horizon)
        self._seen: set[str] = set()
        self._last_poll = -1.0

        if generator is None:
            directory = Path(
                generator_dir
                or Path(__file__).resolve().parents[2]
                / "Assignment_2_Emergency_Response"
            )
            generator = _load_generator(
                directory,
                seed=seed,
                day=day,
                split=split,
                demand_scale=demand_scale,
            )
        self._generator = generator

    def poll(self, now: float) -> list[Incident]:
        if now < self._last_poll - TIME_EPSILON:
            raise ValueError(
                f"feed time must be nondecreasing: {now} < {self._last_poll}"
            )
        self._last_poll = now
        # Imported lazily: src.io's package __init__ imports the writer,
        # which imports the engine, so a module-level import here would be
        # circular at engine import time.
        from src.io.loader import incident_from_row

        rows = self._generator.release_until(now)  # type: ignore[attr-defined]
        released: list[Incident] = []
        for row in rows:
            incident = incident_from_row(
                row, source=f"generator seed/day/split row {row.get('incident_id')!r}"
            )
            if incident.incident_id in self._seen:
                raise ValueError(
                    f"generator released duplicate incident "
                    f"{incident.incident_id!r}"
                )
            self._seen.add(incident.incident_id)
            released.append(incident)
        return released

    def next_release_time(self, now: float) -> float | None:
        if now >= self._horizon - TIME_EPSILON:
            return None
        return min(now + self._poll_interval, self._horizon)


def load_generator_module(directory: str | Path) -> object:
    """Import the starter generator module without modifying it.

    The starter module uses an absolute ``demand_process`` import, so its
    directory must be on ``sys.path`` for the duration of the import.
    """
    directory = Path(directory).resolve()
    if not (directory / "incident_generator.py").is_file():
        raise FileNotFoundError(
            f"incident generator not found in {directory}"
        )
    path = str(directory)
    added = path not in sys.path
    if added:
        sys.path.insert(0, path)
    try:
        return importlib.import_module("incident_generator")
    finally:
        if added:
            try:
                sys.path.remove(path)
            except ValueError:
                pass


def _load_generator(
    directory: Path,
    *,
    seed: int,
    day: int,
    split: str,
    demand_scale: float,
) -> object:
    """Instantiate the starter generator without modifying it."""
    module = load_generator_module(directory)
    return module.IncidentGenerator(  # type: ignore[attr-defined]
        seed=seed,
        day=day,
        split=split,
        demand_scale=demand_scale,
    )
