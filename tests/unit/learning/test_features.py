"""A2 geography and leakage-safe feature tests."""
from __future__ import annotations

import math
from pathlib import Path

from src.domain.entities import Node
from src.io.loader import build_scenario
from src.learning.features import build_schema, features_at
from src.learning.geography import (
    build_geography,
    district_for_node,
    staging_node_for,
)
from src.simulation.feed import GeneratorIncidentFeed


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _city_scenario():
    root = _root()
    return build_scenario(
        root / "Assignment_2_Emergency_Response" / "city",
        require_incidents=False,
    )


def test_geography_has_six_nonempty_districts() -> None:
    scenario = _city_scenario()
    geography = build_geography(scenario.nodes)
    assert [d.district for d in geography.districts] == list(range(6))
    assert all(d.nodes for d in geography.districts)
    for info in geography.districts:
        assert district_for_node(geography, info.staging_node) == info.district
        assert staging_node_for(geography, info.district) == info.staging_node


def test_geography_is_deterministic() -> None:
    nodes = [
        Node(id=f"N{i}", name=f"N{i}", x=float((i % 3) * 6000 + 100),
             y=float((i // 3) * 6000 + 100), type="normal")
        for i in range(6)
    ]
    first = build_geography(nodes)
    second = build_geography(reversed(nodes))
    assert first == second


def test_feature_schema_size_and_names() -> None:
    scenario = _city_scenario()
    geography = build_geography(scenario.nodes)
    schema = build_schema(scenario, geography)
    assert schema.districts == tuple(range(6))
    assert len(schema.skills) == 11
    assert schema.size == 3 + 2 * 6 * 11 + 4 + 6 * 11
    assert len(set(schema.feature_names)) == schema.size
    assert schema.output_size == 66


def test_features_prefix_equals_full_filtered() -> None:
    root = _root()
    scenario = _city_scenario()
    geography = build_geography(scenario.nodes)
    schema = build_schema(scenario, geography)
    feed = GeneratorIncidentFeed(
        seed=42,
        day=0,
        split="training",
        horizon=1800.0,
        generator_dir=root / "Assignment_2_Emergency_Response",
    )
    incidents = feed.poll(1800.0)
    now = 900.0
    prefix = [i for i in incidents if i.timestamp <= now]
    full = features_at(now, incidents, scenario, schema, geography)
    truncated = features_at(now, prefix, scenario, schema, geography)
    assert full == truncated
    assert len(full) == schema.size
    assert all(math.isfinite(v) for v in full)


def test_demand_counts_only_released_window() -> None:
    scenario = _city_scenario()
    geography = build_geography(scenario.nodes)
    schema = build_schema(scenario, geography)
    incidents = GeneratorIncidentFeed(
        seed=42,
        day=0,
        split="training",
        horizon=3600.0,
        generator_dir=_root() / "Assignment_2_Emergency_Response",
    ).poll(3600.0)
    now = 1800.0
    vector = features_at(now, incidents, scenario, schema, geography)
    demand = {
        name: value for name, value in zip(schema.feature_names, vector)
        if name.startswith("demand_1800_")
    }
    assert any(value > 0 for value in demand.values())
