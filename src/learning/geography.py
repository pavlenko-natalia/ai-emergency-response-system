"""Public city geography for the demand model and repositioning policy.

The supplied generator uses a fixed 3x2 district grid:

    district = int(x // 5000) + 3 * int(y // 5000)

That formula is public (the starter README describes the city), so deriving
districts here does not leak generator internals.  A district's staging node
is the node closest to the district centroid; ties break on node id.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from src.domain.entities import Node

DISTRICT_COUNT = 6
DISTRICT_SIZE = 5000.0


@dataclass(frozen=True)
class DistrictInfo:
    district: int
    nodes: tuple[str, ...]
    centroid_x: float
    centroid_y: float
    staging_node: str


@dataclass(frozen=True)
class Geography:
    districts: tuple[DistrictInfo, ...]
    node_district: Mapping[str, int]

    @property
    def staging_nodes(self) -> dict[int, str]:
        return {d.district: d.staging_node for d in self.districts}

    @property
    def district_count(self) -> int:
        return len(self.districts)


def district_of(node: Node) -> int:
    """Public 3x2 grid mapping used by the supplied city generator."""
    return int(node.x // DISTRICT_SIZE) + 3 * int(node.y // DISTRICT_SIZE)


def build_geography(nodes: Iterable[Node]) -> Geography:
    """Group nodes into districts and choose a deterministic staging node."""
    grouped: dict[int, list[Node]] = {}
    node_district: dict[str, int] = {}
    for node in nodes:
        district = district_of(node)
        if not (0 <= district < DISTRICT_COUNT):
            raise ValueError(
                f"node {node.id!r} maps to district {district}, "
                f"outside [0, {DISTRICT_COUNT})"
            )
        if node.id in node_district:
            raise ValueError(f"duplicate node id {node.id!r}")
        node_district[node.id] = district
        grouped.setdefault(district, []).append(node)

    missing = [d for d in range(DISTRICT_COUNT) if d not in grouped]
    if missing:
        raise ValueError(f"districts without nodes: {missing}")

    infos: list[DistrictInfo] = []
    for district in range(DISTRICT_COUNT):
        members = grouped[district]
        cx = sum(n.x for n in members) / len(members)
        cy = sum(n.y for n in members) / len(members)
        staging = min(
            members,
            key=lambda n: ((n.x - cx) ** 2 + (n.y - cy) ** 2, n.id),
        )
        infos.append(DistrictInfo(
            district=district,
            nodes=tuple(sorted(n.id for n in members)),
            centroid_x=cx,
            centroid_y=cy,
            staging_node=staging.id,
        ))
    return Geography(districts=tuple(infos), node_district=node_district)


def district_for_node(geography: Geography, node_id: str) -> int:
    try:
        return geography.node_district[node_id]
    except KeyError as exc:
        raise ValueError(f"unknown node {node_id!r}") from exc


def staging_node_for(geography: Geography, district: int) -> str:
    for info in geography.districts:
        if info.district == district:
            return info.staging_node
    raise ValueError(f"unknown district {district!r}")
