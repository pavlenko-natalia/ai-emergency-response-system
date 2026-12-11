"""Offline training data for the district/skill demand model.

A training example at simulation time ``now`` pairs

* **features** derived only from incidents with ``timestamp <= now``
  (plus public city/roster/shift data), and
* **targets**: how many incidents per district and skill are released in
  ``(now, now + target_window]``.

The target window is future information, which is legitimate for *offline*
supervised training on historical days.  At inference time the model is
never given future rows: :func:`src.learning.features.features_at` filters
them out and the engine only passes released incidents.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import TIME_EPSILON
from src.domain.entities import Incident
from src.domain.scenario import Scenario
from src.io.loader import incident_from_row
from src.learning.features import FeatureSchema, features_at
from src.learning.geography import Geography, district_for_node
from src.simulation.feed import load_generator_module

DEFAULT_TARGET_WINDOW_S = 1800.0
DEFAULT_SAMPLE_STEP_S = 1800.0
DEFAULT_DAY_HORIZON_S = 43_200.0

DEFAULT_GENERATOR_DIR = (
    Path(__file__).resolve().parents[2] / "Assignment_2_Emergency_Response"
)


@dataclass(frozen=True)
class DemandExample:
    now: float
    features: tuple[float, ...]
    targets: tuple[float, ...]


def generate_day_rows(
    seed: int,
    day: int,
    split: str,
    *,
    generator_dir: str | Path | None = None,
    demand_scale: float = 1.0,
) -> list[dict[str, str]]:
    """Generate one historical day with the supplied starter generator."""
    module = load_generator_module(generator_dir or DEFAULT_GENERATOR_DIR)
    return list(module.generate_incidents(  # type: ignore[attr-defined]
        seed=seed,
        day=day,
        split=split,
        demand_scale=demand_scale,
    ))


def incidents_from_rows(
    rows: Iterable[Mapping[str, Any]], *, source: str = "training row"
) -> list[Incident]:
    incidents = [
        incident_from_row(row, source=f"{source} {idx}")
        for idx, row in enumerate(rows)
    ]
    incidents.sort(key=lambda i: (i.timestamp, i.incident_id))
    return incidents


def target_vector(
    now: float,
    incidents: Sequence[Incident],
    schema: FeatureSchema,
    geography: Geography,
    *,
    target_window: float,
) -> tuple[float, ...]:
    """Count incidents released in ``(now, now + target_window]``."""
    skill_index = {skill: idx for idx, skill in enumerate(schema.skills)}
    district_index = {
        district: idx for idx, district in enumerate(schema.districts)
    }
    counts = [0.0] * schema.output_size
    upper = now + target_window
    for incident in incidents:
        if incident.timestamp <= now + TIME_EPSILON:
            continue
        if incident.timestamp > upper + TIME_EPSILON:
            continue
        district = district_for_node(geography, incident.location)
        d_idx = district_index.get(district)
        if d_idx is None:
            continue
        for skill in incident.required_capabilities:
            s_idx = skill_index.get(skill)
            if s_idx is not None:
                counts[d_idx * len(schema.skills) + s_idx] += 1.0
    return tuple(counts)


def examples_from_incidents(
    incidents: Sequence[Incident],
    scenario: Scenario,
    schema: FeatureSchema,
    geography: Geography,
    *,
    step: float = DEFAULT_SAMPLE_STEP_S,
    target_window: float = DEFAULT_TARGET_WINDOW_S,
    horizon: float = DEFAULT_DAY_HORIZON_S,
) -> list[DemandExample]:
    """Slice one day into ``(features, next-window targets)`` examples."""
    if step <= 0:
        raise ValueError("step must be > 0")
    if target_window <= 0:
        raise ValueError("target_window must be > 0")
    if not math.isfinite(horizon) or horizon < 0:
        raise ValueError("horizon must be finite and >= 0")

    ordered = sorted(incidents, key=lambda i: (i.timestamp, i.incident_id))
    examples: list[DemandExample] = []
    now = 0.0
    while now <= horizon + TIME_EPSILON:
        known = [
            incident for incident in ordered
            if incident.timestamp <= now + TIME_EPSILON
        ]
        examples.append(DemandExample(
            now=now,
            features=tuple(features_at(
                now, known, scenario, schema, geography
            )),
            targets=target_vector(
                now, ordered, schema, geography,
                target_window=target_window,
            ),
        ))
        now += step
    return examples


def build_examples_for_day(
    seed: int,
    day: int,
    split: str,
    scenario: Scenario,
    schema: FeatureSchema,
    geography: Geography,
    *,
    generator_dir: str | Path | None = None,
    demand_scale: float = 1.0,
    step: float = DEFAULT_SAMPLE_STEP_S,
    target_window: float = DEFAULT_TARGET_WINDOW_S,
    horizon: float = DEFAULT_DAY_HORIZON_S,
) -> list[DemandExample]:
    rows = generate_day_rows(
        seed, day, split,
        generator_dir=generator_dir,
        demand_scale=demand_scale,
    )
    incidents = incidents_from_rows(
        rows, source=f"{split} day {day}"
    )
    return examples_from_incidents(
        incidents, scenario, schema, geography,
        step=step, target_window=target_window, horizon=horizon,
    )


def build_examples(
    days: Iterable[int],
    split: str,
    scenario: Scenario,
    schema: FeatureSchema,
    geography: Geography,
    *,
    seed: int = 42,
    generator_dir: str | Path | None = None,
    demand_scale: float = 1.0,
    step: float = DEFAULT_SAMPLE_STEP_S,
    target_window: float = DEFAULT_TARGET_WINDOW_S,
    horizon: float = DEFAULT_DAY_HORIZON_S,
) -> list[DemandExample]:
    """Collect examples for a set of whole days (no cross-split leakage)."""
    collected: list[DemandExample] = []
    for day in days:
        collected.extend(build_examples_for_day(
            seed, day, split, scenario, schema, geography,
            generator_dir=generator_dir,
            demand_scale=demand_scale,
            step=step,
            target_window=target_window,
            horizon=horizon,
        ))
    return collected
