"""Immutable domain entities and enums for the emergency response system.

All entities are frozen dataclasses: hashable, safe to pass between layers,
and cheap to copy. Units follow the assignment:
  * distances in metres,
  * speeds in metres / second,
  * all times (timestamps, deadlines, durations) in seconds.

Enums use the ``str`` mixin so members are JSON-serialisable as their value
and can be constructed from the raw CSV strings (e.g. ``Priority("Critical")``).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class _StrEnum(str, Enum):
    """``str``+``Enum`` mixin whose ``str()`` returns the underlying value.

    Python 3.10 only exposes the class-prefixed form via the default ``str()``
    (``"Priority.CRITICAL"``), which is inconvenient for logging and for
    ``json.dumps`` fallbacks. Overriding ``__str__`` gives the clean value
    while keeping ``repr()`` diagnostic (``<Priority.CRITICAL: 'Critical'>``).
    """

    def __str__(self) -> str:
        return self.value


class Availability(_StrEnum):
    """Whether a responder can be dispatched immediately or is busy."""

    AVAILABLE = "Available"
    BUSY = "Busy"


class Priority(_StrEnum):
    """Incident severity, ordered highest to lowest."""

    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class RoadStatus(_StrEnum):
    """True physical status of a road edge (Bayesian latent variable)."""

    OPEN = "Open"
    CONGESTED = "Congested"
    BLOCKED = "Blocked"


class TrafficState(_StrEnum):
    """Latent traffic level of a road edge (HMM hidden state)."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Weather(_StrEnum):
    """Weather condition attached to a road report."""

    CLEAR = "Clear"
    RAIN = "Rain"
    STORM = "Storm"


class ReportSource(_StrEnum):
    """Origin of a road-status report."""

    CITIZEN = "Citizen"
    POLICE = "Police"
    SENSOR = "Sensor"


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Node:
    """A location in the city graph (junction, hospital, police station, ...)."""

    id: str
    name: str
    x: float
    y: float
    type: str

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Node.id must be a non-empty string")


@dataclass(frozen=True)
class Road:
    """A directed edge between two nodes.

    A physical bidirectional road appears as two ``Road`` records with reversed
    ``src`` / ``dst`` and identical attributes, per the dataset convention.
    """

    src: str
    dst: str
    distance: float   # metres
    speed: float      # m/s
    road_type: str

    def __post_init__(self) -> None:
        if self.distance <= 0:
            raise ValueError(f"Road.distance must be > 0, got {self.distance!r}")
        if self.speed <= 0:
            raise ValueError(f"Road.speed must be > 0, got {self.speed!r}")


@dataclass(frozen=True)
class Responder:
    """An emergency unit that can be dispatched to incidents.

    ``capabilities`` may be passed as any iterable of strings; it is coerced
    to a ``frozenset`` in ``__post_init__`` so membership tests and hashing
    are cheap. ``availability`` and ``time_until_available`` describe the state
    at ``t = 0``; the simulation engine owns the evolving state thereafter.
    """

    responder_id: str
    type: str                        # "Ambulance" | "PoliceUnit" | "FireTruck"
    start_location: str
    capabilities: frozenset[str]
    availability: Availability
    time_until_available: float      # seconds from t=0

    def __post_init__(self) -> None:
        # Accept any iterable; store as frozenset.
        object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        # Coerce enum from a raw string (Postel's law — be liberal on input).
        if not isinstance(self.availability, Availability):
            object.__setattr__(
                self, "availability", Availability(self.availability)
            )
        if self.time_until_available < 0:
            raise ValueError(
                f"Responder.time_until_available must be >= 0, "
                f"got {self.time_until_available!r}"
            )


@dataclass(frozen=True)
class Incident:
    """A single emergency event requiring a capable responder.

    ``deadline`` is an ABSOLUTE simulation time: the responder must *arrive*
    at ``location`` at or before ``deadline``. ``timestamp`` is when the
    incident becomes known. ``time_required`` is how long the responder stays
    busy *after* arrival.
    """

    incident_id: str
    location: str
    priority: Priority
    deadline: float                # absolute simulation time
    required_capability: str
    timestamp: float               # when the incident becomes known
    time_required: float           # busy time after arrival

    def __post_init__(self) -> None:
        if not isinstance(self.priority, Priority):
            object.__setattr__(self, "priority", Priority(self.priority))
        if self.timestamp < 0:
            raise ValueError(
                f"Incident.timestamp must be >= 0, got {self.timestamp!r}"
            )
        if self.time_required <= 0:
            raise ValueError(
                f"Incident.time_required must be > 0, "
                f"got {self.time_required!r}"
            )


@dataclass(frozen=True)
class RoadReport:
    """A single noisy observation of a road's status from one source."""

    src: str
    dst: str
    weather: Weather
    source: ReportSource
    reported_status: RoadStatus

    def __post_init__(self) -> None:
        if not isinstance(self.weather, Weather):
            object.__setattr__(self, "weather", Weather(self.weather))
        if not isinstance(self.source, ReportSource):
            object.__setattr__(self, "source", ReportSource(self.source))
        if not isinstance(self.reported_status, RoadStatus):
            object.__setattr__(
                self, "reported_status", RoadStatus(self.reported_status)
            )