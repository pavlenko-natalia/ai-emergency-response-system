"""Leakage-safe features for the district/skill demand model.

Hard rule: a feature vector at time ``now`` may use only

* public city/roster/shift data,
* incidents with ``timestamp <= now`` (already released).

It may **not** use the generator seed, split/day metadata, future incident
rows, hidden demand state, or incident ids.  ``test_features`` checks the
prefix property: a truncated incident list produces the same vector as the
full list filtered to the same time.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.config import TIME_EPSILON
from src.domain.entities import Incident, Priority, Responder
from src.domain.scenario import Scenario
from src.learning.geography import Geography, district_for_node

PRIORITY_LABELS: tuple[str, ...] = tuple(p.value for p in Priority)
DEFAULT_WINDOWS: tuple[float, ...] = (1800.0, 7200.0)
DEFAULT_DAY_HORIZON = 43_200.0
DEFAULT_PRIORITY_WINDOW = 3600.0


@dataclass(frozen=True)
class FeatureSchema:
    districts: tuple[int, ...]
    skills: tuple[str, ...]
    windows: tuple[float, ...]
    feature_names: tuple[str, ...]
    day_horizon: float = DEFAULT_DAY_HORIZON
    priority_window: float = DEFAULT_PRIORITY_WINDOW

    def __post_init__(self) -> None:
        if not self.districts:
            raise ValueError("FeatureSchema.districts must not be empty")
        if not self.skills:
            raise ValueError("FeatureSchema.skills must not be empty")
        if any(w <= 0 for w in self.windows):
            raise ValueError("FeatureSchema.windows must be positive")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("FeatureSchema.feature_names must be unique")

    @property
    def size(self) -> int:
        return len(self.feature_names)

    @property
    def output_size(self) -> int:
        return len(self.districts) * len(self.skills)

    def output_labels(self) -> tuple[tuple[int, str], ...]:
        return tuple(
            (d, s) for d in self.districts for s in self.skills
        )

    def index_of(self, name: str) -> int:
        try:
            return self.feature_names.index(name)
        except ValueError as exc:
            raise KeyError(f"unknown feature {name!r}") from exc

    def to_dict(self) -> dict[str, object]:
        return {
            "districts": list(self.districts),
            "skills": list(self.skills),
            "windows": list(self.windows),
            "feature_names": list(self.feature_names),
            "day_horizon": self.day_horizon,
            "priority_window": self.priority_window,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "FeatureSchema":
        return cls(
            districts=tuple(int(d) for d in data["districts"]),
            skills=tuple(str(s) for s in data["skills"]),
            windows=tuple(float(w) for w in data["windows"]),
            feature_names=tuple(str(n) for n in data["feature_names"]),
            day_horizon=float(data.get("day_horizon", DEFAULT_DAY_HORIZON)),
            priority_window=float(
                data.get("priority_window", DEFAULT_PRIORITY_WINDOW)
            ),
        )


def build_schema(
    scenario: Scenario,
    geography: Geography,
    *,
    windows: Sequence[float] = DEFAULT_WINDOWS,
    day_horizon: float = DEFAULT_DAY_HORIZON,
    priority_window: float = DEFAULT_PRIORITY_WINDOW,
) -> FeatureSchema:
    """Derive a fixed schema from public roster capabilities."""
    skills = tuple(sorted({
        skill for responder in scenario.responders
        for skill in responder.capabilities
    }))
    districts = tuple(sorted(d.district for d in geography.districts))
    windows = tuple(float(w) for w in windows)
    names: list[str] = ["time_fraction", "time_sin", "time_cos"]
    for window in windows:
        label = int(window)
        for district in districts:
            for skill in skills:
                names.append(f"demand_{label}_{district}_{skill}")
    for priority in PRIORITY_LABELS:
        names.append(f"priority_{int(priority_window)}_{priority}")
    for district in districts:
        for skill in skills:
            names.append(f"supply_{district}_{skill}")
    return FeatureSchema(
        districts=districts,
        skills=skills,
        windows=windows,
        feature_names=tuple(names),
        day_horizon=day_horizon,
        priority_window=priority_window,
    )


def _responder_district(
    responder: Responder, geography: Geography
) -> int:
    return district_for_node(geography, responder.start_location)


def features_at(
    now: float,
    known_incidents: Iterable[Incident],
    scenario: Scenario,
    schema: FeatureSchema,
    geography: Geography,
) -> list[float]:
    """Build one leakage-safe feature vector at ``now``.

    ``known_incidents`` is the released set; future rows must not be passed.
    Rows with ``timestamp > now`` are ignored defensively.
    """
    if not math.isfinite(now):
        raise ValueError(f"now must be finite, got {now!r}")

    released: list[tuple[float, int, frozenset[str], Priority]] = []
    for incident in known_incidents:
        if incident.timestamp > now + TIME_EPSILON:
            continue
        released.append((
            incident.timestamp,
            district_for_node(geography, incident.location),
            incident.required_capabilities,
            incident.priority,
        ))

    fraction = (now / schema.day_horizon) if schema.day_horizon else 0.0
    angle = 2.0 * math.pi * fraction
    values: dict[str, float] = {
        "time_fraction": fraction,
        "time_sin": math.sin(angle),
        "time_cos": math.cos(angle),
    }

    for window in schema.windows:
        lower = now - window
        label = int(window)
        counts: dict[tuple[int, str], int] = {}
        for ts, district, skills, _priority in released:
            if ts + TIME_EPSILON <= lower:
                continue
            for skill in skills:
                key = (district, skill)
                counts[key] = counts.get(key, 0) + 1
        for district in schema.districts:
            for skill in schema.skills:
                values[f"demand_{label}_{district}_{skill}"] = float(
                    counts.get((district, skill), 0)
                )

    priority_lower = now - schema.priority_window
    priority_counts = {p: 0 for p in PRIORITY_LABELS}
    for ts, _district, _skills, priority in released:
        if ts + TIME_EPSILON > priority_lower:
            priority_counts[priority.value] += 1
    for priority in PRIORITY_LABELS:
        values[f"priority_{int(schema.priority_window)}_{priority}"] = float(
            priority_counts[priority]
        )

    supply: dict[tuple[int, str], int] = {}
    for responder in scenario.responders:
        if not responder.is_on_duty(now):
            continue
        district = _responder_district(responder, geography)
        for skill in responder.capabilities:
            key = (district, skill)
            supply[key] = supply.get(key, 0) + 1
    for district in schema.districts:
        for skill in schema.skills:
            values[f"supply_{district}_{skill}"] = float(
                supply.get((district, skill), 0)
            )

    return [values[name] for name in schema.feature_names]
