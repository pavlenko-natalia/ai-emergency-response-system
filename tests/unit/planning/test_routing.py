"""Unit tests for src.planning.routing (Stage 7)."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest

from src.domain.entities import Node, Road, RoadStatus, TrafficState
from src.domain.graph import Graph
from src.io.loader import build_scenario
from src.planning.routing import AStarRouter, Route, UcsRouter
from src.planning.travel_time import EdgeCostModel, build_edge_cost_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_OPEN = {s: (1.0 if s == RoadStatus.OPEN else 0.0) for s in RoadStatus}
_LOW = {t: (1.0 if t == TrafficState.LOW else 0.0) for t in TrafficState}


def _node(id_: str, x: float, y: float) -> Node:
    return Node(id=id_, name=id_, x=x, y=y, type="normal")


def _road(src: str, dst: str, distance: float, speed: float) -> Road:
    return Road(src=src, dst=dst, distance=distance, speed=speed, road_type="main")


def _open_low_model(graph: Graph) -> EdgeCostModel:
    """Cost model where cost == distance / speed (no congestion, no traffic)."""
    return EdgeCostModel(
        graph=graph,
        status_beliefs={},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _make_model(
    graph: Graph,
    beliefs: dict[tuple[str, str], dict[RoadStatus, float]] | None = None,
) -> EdgeCostModel:
    return EdgeCostModel(
        graph=graph,
        status_beliefs=beliefs or {},
        traffic_beliefs={},
        status_fallback=_OPEN,
        traffic_fallback=_LOW,
    )


def _node_ids(tiny_dir: Path) -> list[str]:
    return [n.id for n in build_scenario(tiny_dir).graph.nodes_iter()]


# ---------------------------------------------------------------------------
# Synthetic graph fixtures
# ---------------------------------------------------------------------------

def _diamond_graph() -> Graph:
    """Two paths A → D with *strictly* different costs; all roads euclidean-safe.

    Node coordinates and derived road distances (``distance == euclidean``):

        A=(10, 0)
        B=( 0,10)   C=(15, 5)   D=(10,20)   E=(15,15)   F=(25,15)

    Path 1:  A → B → D          ≈ 14.14 + 14.14      ≈ 28.28
    Path 2:  A → C → E → D      ≈  7.07 + 10 + 7.07  ≈ 24.14   ← strictly cheaper

    Because every ``road.distance`` equals the Euclidean distance of its
    endpoints, the A* heuristic invariant ``distance >= euclidean`` holds
    with equality and the heuristic stays enabled. The extra edges
    (B→E and dangling E→F) make the search non-trivial without altering
    which path is optimal.

    Prior fixture was buggy on two counts, now fixed:
      * C→E and E→D had ``distance`` smaller than their Euclidean length,
        which is physically impossible and breaks A* admissibility;
      * the two path costs summed to 20 = 20 (a tie), so UCS/A* legitimately
        returned whichever path they happened to encounter first.
    """
    nodes = [
        _node("A", 10.0,  0.0),
        _node("B",  0.0, 10.0),
        _node("C", 15.0,  5.0),
        _node("D", 10.0, 20.0),
        _node("E", 15.0, 15.0),
        _node("F", 25.0, 15.0),
    ]
    nd = {n.id: n for n in nodes}

    def _r(u: str, v: str) -> Road:
        d = math.hypot(nd[u].x - nd[v].x, nd[u].y - nd[v].y)
        return _road(u, v, d, 1.0)

    roads = [
        _r("A", "B"), _r("B", "D"),
        _r("A", "C"), _r("C", "E"), _r("E", "D"),
        _r("B", "E"),
        _r("E", "F"),
    ]
    return Graph(nodes, roads)


def _chain_graph() -> Graph:
    """A - B - C - D (linear, no shortcuts)."""
    nodes = [
        _node("A", 0.0, 0.0),
        _node("B", 10.0, 0.0),
        _node("C", 20.0, 0.0),
        _node("D", 30.0, 0.0),
    ]
    roads = [
        _road("A", "B", 10.0, 1.0),
        _road("B", "C", 10.0, 1.0),
        _road("C", "D", 10.0, 1.0),
    ]
    return Graph(nodes, roads)


# ---------------------------------------------------------------------------
# Route dataclass invariants
# ---------------------------------------------------------------------------

def test_route_is_frozen() -> None:
    import dataclasses
    r = Route(path=["A", "B"], total_time=1.0, total_distance=5.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.total_time = 2.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# UcsRouter — synthetic graphs
# ---------------------------------------------------------------------------

def test_ucs_src_equals_dst() -> None:
    g = _diamond_graph()
    router = UcsRouter(g)
    r = router.route("A", "A", _open_low_model(g))
    assert r == Route(path=["A"], total_time=0.0, total_distance=0.0)


def test_ucs_unknown_src_returns_none() -> None:
    g = _diamond_graph()
    router = UcsRouter(g)
    assert router.route("Z", "A", _open_low_model(g)) is None


def test_ucs_unknown_dst_returns_none() -> None:
    g = _diamond_graph()
    router = UcsRouter(g)
    assert router.route("A", "Z", _open_low_model(g)) is None


def test_ucs_picks_cheapest_of_two_paths() -> None:
    """UCS must choose the cheaper of two genuine alternatives (no tie)."""
    g = _diamond_graph()
    r = UcsRouter(g).route("A", "D", _open_low_model(g))
    assert r is not None

    path_1_cost = g.road("A", "B").distance + g.road("B", "D").distance
    path_2_cost = (
        g.road("A", "C").distance
        + g.road("C", "E").distance
        + g.road("E", "D").distance
    )
    assert path_2_cost < path_1_cost, (
        "fixture invariant: path 2 must be strictly cheaper than path 1; "
        f"got {path_2_cost:.3f} vs {path_1_cost:.3f}"
    )
    assert r.path == ["A", "C", "E", "D"]
    assert r.total_time == pytest.approx(path_2_cost)


def test_ucs_chain_path() -> None:
    g = _chain_graph()
    r = UcsRouter(g).route("A", "D", _open_low_model(g))
    assert r is not None
    assert r.path == ["A", "B", "C", "D"]
    assert r.total_time == pytest.approx(30.0)
    assert r.total_distance == pytest.approx(30.0)


def test_ucs_unreachable_returns_none() -> None:
    """Disconnected graph."""
    nodes = [_node("A", 0.0, 0.0), _node("B", 10.0, 0.0), _node("C", 20.0, 0.0)]
    roads = [_road("A", "B", 10.0, 1.0)]  # C isolated
    g = Graph(nodes, roads)
    assert UcsRouter(g).route("A", "C", _open_low_model(g)) is None


def test_ucs_respects_impassable_edges() -> None:
    """Blocking C→E forces the detour A→B→D."""
    g = _diamond_graph()
    blocked = {s: (1.0 if s == RoadStatus.BLOCKED else 0.0) for s in RoadStatus}
    model = _make_model(g, beliefs={("C", "E"): blocked})

    r = UcsRouter(g).route("A", "D", model)
    assert r is not None
    expected_cost = g.road("A", "B").distance + g.road("B", "D").distance
    assert r.total_time == pytest.approx(expected_cost)
    for i in range(len(r.path) - 1):
        assert (r.path[i], r.path[i + 1]) != ("C", "E")


def test_ucs_returns_none_when_all_paths_blocked() -> None:
    """Block every edge; UCS cannot reach dst."""
    g = _chain_graph()
    blocked = {s: (1.0 if s == RoadStatus.BLOCKED else 0.0) for s in RoadStatus}
    beliefs = {(u, v): blocked for u, v in [("A", "B"), ("B", "C"), ("C", "D")]}
    model = _make_model(g, beliefs=beliefs)
    assert UcsRouter(g).route("A", "D", model) is None


# ---------------------------------------------------------------------------
# AStarRouter — synthetic graphs
# ---------------------------------------------------------------------------

def test_astar_src_equals_dst() -> None:
    g = _diamond_graph()
    r = AStarRouter(g).route("A", "A", _open_low_model(g))
    assert r == Route(path=["A"], total_time=0.0, total_distance=0.0)


def test_astar_unknown_src_returns_none() -> None:
    g = _diamond_graph()
    assert AStarRouter(g).route("Z", "A", _open_low_model(g)) is None


def test_astar_unknown_dst_returns_none() -> None:
    g = _diamond_graph()
    assert AStarRouter(g).route("A", "Z", _open_low_model(g)) is None


def test_astar_picks_cheapest_of_two_paths() -> None:
    """A* must choose the cheaper of two genuine alternatives (no tie)."""
    g = _diamond_graph()
    r = AStarRouter(g).route("A", "D", _open_low_model(g))
    assert r is not None

    path_1_cost = g.road("A", "B").distance + g.road("B", "D").distance
    path_2_cost = (
        g.road("A", "C").distance
        + g.road("C", "E").distance
        + g.road("E", "D").distance
    )
    assert path_2_cost < path_1_cost
    assert r.path == ["A", "C", "E", "D"]
    assert r.total_time == pytest.approx(path_2_cost)


def test_astar_respects_impassable_edges() -> None:
    """Blocking C→E forces the detour A→B→D under A* as well."""
    g = _diamond_graph()
    blocked = {s: (1.0 if s == RoadStatus.BLOCKED else 0.0) for s in RoadStatus}
    model = _make_model(g, beliefs={("C", "E"): blocked})

    r = AStarRouter(g).route("A", "D", model)
    assert r is not None
    expected_cost = g.road("A", "B").distance + g.road("B", "D").distance
    assert r.total_time == pytest.approx(expected_cost)


def test_astar_unreachable_returns_none() -> None:
    nodes = [_node("A", 0.0, 0.0), _node("B", 10.0, 0.0), _node("C", 20.0, 0.0)]
    roads = [_road("A", "B", 10.0, 1.0)]
    g = Graph(nodes, roads)
    assert AStarRouter(g).route("A", "C", _open_low_model(g)) is None


# ---------------------------------------------------------------------------
# A* heuristic: enabled / disabled / admissibility
# ---------------------------------------------------------------------------

def test_astar_heuristic_enabled_on_euclidean_safe_graph() -> None:
    """Roads satisfy distance >= euclidean, so the heuristic stays on."""
    router = AStarRouter(_diamond_graph())
    assert router._heuristic_enabled is True
    # Positive heuristic for distinct nodes.
    assert router.heuristic("A", "D") > 0.0


def test_astar_heuristic_is_zero_for_dst() -> None:
    router = AStarRouter(_diamond_graph())
    assert router.heuristic("D", "D") == pytest.approx(0.0)


def test_astar_heuristic_disabled_when_road_shorter_than_euclidean(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Craft a graph where road.distance < euclidean; heuristic must be off."""
    nodes = [
        _node("A", 0.0, 0.0),
        _node("B", 100.0, 0.0),  # euclidean = 100
        _node("C", 200.0, 0.0),
    ]
    roads = [
        _road("A", "B", 50.0, 10.0),    # SHORTER than euclidean 100
        _road("B", "C", 100.0, 10.0),
        _road("A", "C", 300.0, 10.0),
    ]
    g = Graph(nodes, roads)
    with caplog.at_level(logging.WARNING, logger="src.planning.routing"):
        router = AStarRouter(g)
    assert router._heuristic_enabled is False
    assert router.heuristic("A", "C") == 0.0
    assert any("disabling heuristic" in r.message for r in caplog.records)


def test_astar_still_optimal_when_heuristic_disabled() -> None:
    """A* with h ≡ 0 must produce the same route as UCS."""
    nodes = [
        _node("A", 0.0, 0.0),
        _node("B", 100.0, 0.0),
        _node("C", 200.0, 0.0),
    ]
    roads = [
        _road("A", "B", 50.0, 10.0),   # violates invariant → heuristic off
        _road("B", "C", 100.0, 10.0),
        _road("A", "C", 300.0, 10.0),
    ]
    g = Graph(nodes, roads)
    model = _open_low_model(g)
    astar = AStarRouter(g)
    ucs = UcsRouter(g)
    assert astar._heuristic_enabled is False
    r_a = astar.route("A", "C", model)
    r_u = ucs.route("A", "C", model)
    assert r_a is not None and r_u is not None
    assert r_a.total_time == pytest.approx(r_u.total_time)
    # The optimal route uses A-B-C = 50 + 100 = 150 (not A-C = 300).
    assert r_a.path == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Route structure invariants (synthetic)
# ---------------------------------------------------------------------------

def test_route_path_is_edge_connected() -> None:
    g = _chain_graph()
    r = UcsRouter(g).route("A", "D", _open_low_model(g))
    assert r is not None
    for i in range(len(r.path) - 1):
        assert g.road(r.path[i], r.path[i + 1]) is not None


def test_route_total_time_matches_edge_costs() -> None:
    g = _diamond_graph()
    model = _open_low_model(g)
    r = UcsRouter(g).route("A", "D", model)
    assert r is not None
    manual = sum(
        model.edge_cost(r.path[i], r.path[i + 1])
        for i in range(len(r.path) - 1)
    )
    assert r.total_time == pytest.approx(manual)


def test_route_total_distance_matches_roads() -> None:
    g = _diamond_graph()
    r = UcsRouter(g).route("A", "D", _open_low_model(g))
    assert r is not None
    manual = sum(
        g.road(r.path[i], r.path[i + 1]).distance  # type: ignore[union-attr]
        for i in range(len(r.path) - 1)
    )
    assert r.total_distance == pytest.approx(manual)


# ---------------------------------------------------------------------------
# Integration: A* vs UCS on the tiny fixture
# ---------------------------------------------------------------------------

def test_astar_matches_ucs_cost_on_all_pairs(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    ucs = UcsRouter(scenario.graph)
    astar = AStarRouter(scenario.graph)
    node_ids = [n.id for n in scenario.graph.nodes_iter()]

    for src in node_ids:
        for dst in node_ids:
            r_u = ucs.route(src, dst, cost)
            r_a = astar.route(src, dst, cost)
            if r_u is None:
                assert r_a is None, f"A* found a route where UCS failed: {src}->{dst}"
            else:
                assert r_a is not None, f"A* missed a route: {src}->{dst}"
                assert r_a.total_time == pytest.approx(r_u.total_time, rel=1e-9), (
                    f"cost mismatch {src}->{dst}: "
                    f"A*={r_a.total_time}, UCS={r_u.total_time}"
                )


def test_astar_heuristic_admissible_on_tiny(tiny_dir: Path) -> None:
    """h(u, dst) <= true_shortest(u, dst) for every pair, empirically."""
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    ucs = UcsRouter(scenario.graph)
    astar = AStarRouter(scenario.graph)
    node_ids = [n.id for n in scenario.graph.nodes_iter()]

    for dst in node_ids:
        for u in node_ids:
            if u == dst:
                continue
            r = ucs.route(u, dst, cost)
            if r is None:
                continue
            h = astar.heuristic(u, dst)
            assert h <= r.total_time + 1e-9, (
                f"heuristic inadmissible at ({u} -> {dst}): "
                f"h={h:.6f} > optimal cost={r.total_time:.6f}"
            )


@pytest.mark.parametrize(
    "src,dst",
    [
        ("H1", "N3"),    # forced detour (direct edge impassable)
        ("N10", "N8"),   # short, directional
        ("N1", "N10"),   # across the graph
        ("H1", "H2"),    # hospital to hospital
    ],
)
def test_astar_expands_no_more_than_ucs(
    tiny_dir: Path, src: str, dst: str
) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    ucs = UcsRouter(scenario.graph)
    astar = AStarRouter(scenario.graph)
    assert ucs.route(src, dst, cost) is not None
    assert astar.route(src, dst, cost) is not None
    assert astar.last_expansions <= ucs.last_expansions, (
        f"{src}->{dst}: A* expanded {astar.last_expansions} > "
        f"UCS expanded {ucs.last_expansions}"
    )


def test_astar_expansions_strictly_less_on_at_least_one_pair(
    tiny_dir: Path,
) -> None:
    """Evidence for the report: A* is not always tied with UCS."""
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    ucs = UcsRouter(scenario.graph)
    astar = AStarRouter(scenario.graph)
    node_ids = [n.id for n in scenario.graph.nodes_iter()]
    found_strict = False
    for src in node_ids:
        for dst in node_ids:
            if src == dst:
                continue
            if ucs.route(src, dst, cost) is None:
                continue
            astar.route(src, dst, cost)
            if astar.last_expansions < ucs.last_expansions:
                found_strict = True
                break
        if found_strict:
            break
    assert found_strict, "A* never expanded fewer nodes than UCS on tiny"


def test_route_returns_deterministic_path(tiny_dir: Path) -> None:
    """Two consecutive calls return the same route (heap tie-breaking stable)."""
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    astar = AStarRouter(scenario.graph)
    r1 = astar.route("N1", "H2", cost)
    r2 = astar.route("N1", "H2", cost)
    assert r1 is not None and r2 is not None
    assert r1.path == r2.path
    assert r1.total_time == r2.total_time


def test_ucs_and_astar_agree_on_route_starts_and_ends(tiny_dir: Path) -> None:
    scenario = build_scenario(tiny_dir)
    cost = build_edge_cost_model(scenario)
    for router in (UcsRouter(scenario.graph), AStarRouter(scenario.graph)):
        r = router.route("N1", "H2", cost)
        assert r is not None
        assert r.path[0] == "N1"
        assert r.path[-1] == "H2"