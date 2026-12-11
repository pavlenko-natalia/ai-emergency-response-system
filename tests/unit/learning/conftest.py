"""Shared fixtures for learning tests: a synthetic six-district city."""
from __future__ import annotations

import pytest

from src.domain.entities import (
    Availability,
    Node,
    Responder,
    Road,
    RoadStatus,
    TrafficState,
)
from src.domain.graph import Graph
from src.domain.scenario import (
    HMMParameters,
    RoadProbabilityTables,
    Scenario,
)
from src.learning.features import build_schema
from src.learning.geography import build_geography

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(node_id: str, district: int) -> Node:
    x = (district % 3) * 6000 + 1000
    y = (district // 3) * 6000 + 1000
    return Node(id=node_id, name=node_id, x=float(x), y=float(y), type="normal")


def _road(src: str, dst: str) -> Road:
    return Road(src=src, dst=dst, distance=100.0, speed=1.0, road_type="main")


def build_synthetic_city(
    *responder_capabilities: frozenset[str],
) -> Scenario:
    nodes = [_node(f"N{d}", d) for d in range(6)]
    pairs = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
    roads = []
    for a, b in pairs:
        roads.append(_road(f"N{a}", f"N{b}"))
        roads.append(_road(f"N{b}", f"N{a}"))
    graph = Graph(nodes, roads)
    if not responder_capabilities:
        responder_capabilities = (frozenset({"A", "B"}),) * 6
    responders = [
        Responder(
            responder_id=f"R{idx}",
            type="Ambulance",
            start_location=f"N{idx}",
            capabilities=capabilities,
            availability=Availability.AVAILABLE,
            time_until_available=0.0,
        )
        for idx, capabilities in enumerate(responder_capabilities)
    ]
    uniform = {t: 1.0 / 3.0 for t in TrafficState}
    return Scenario(
        nodes=nodes,
        roads=roads,
        responders=responders,
        incidents=[],
        road_reports=[],
        observed_traffic={},
        road_cpt=RoadProbabilityTables(
            weather_prior={"Clear": 1.0, "Rain": 0.0, "Storm": 0.0},
            status_given_weather={
                w: _OPEN for w in ("Clear", "Rain", "Storm")
            },
            citizen={s: _OPEN for s in RoadStatus},
            police={s: _OPEN for s in RoadStatus},
            sensor={s: _OPEN for s in RoadStatus},
        ),
        hmm=HMMParameters(
            initial=dict(uniform),
            transition={s: dict(uniform) for s in TrafficState},
            emission={s: dict(uniform) for s in TrafficState},
        ),
        graph=graph,
    )


@pytest.fixture
def synthetic_city() -> Scenario:
    return build_synthetic_city()


@pytest.fixture
def two_responder_city() -> Scenario:
    return build_synthetic_city(frozenset({"A"}), frozenset({"A"}))


@pytest.fixture
def synthetic_geography(synthetic_city):
    return build_geography(synthetic_city.nodes)


@pytest.fixture
def synthetic_schema(synthetic_city, synthetic_geography):
    return build_schema(synthetic_city, synthetic_geography)
