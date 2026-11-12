"""Unit tests for src.domain.graph (Stage 3)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.domain.entities import Node, Road
from src.domain.graph import Graph
from src.io.loader import load_city_graph


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_graph(tiny_dir: Path) -> Graph:
    nodes, roads = load_city_graph(tiny_dir / "city_graph.json")
    return Graph(nodes, roads)


def _mk_node(id_: str) -> Node:
    return Node(id=id_, name=id_, x=0.0, y=0.0, type="normal")


def _mk_road(src: str, dst: str, distance: float = 10.0, speed: float = 10.0) -> Road:
    return Road(src=src, dst=dst, distance=distance, speed=speed, road_type="main")


# ---------------------------------------------------------------------------
# Construction and lookups
# ---------------------------------------------------------------------------

def test_node_and_road_counts(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    assert g.nodes_count() == 12
    assert g.edges_count() == 30


def test_node_lookup(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    n = g.node("H1")
    assert n.id == "H1"
    assert n.type == "hospital"


def test_node_lookup_unknown_raises(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    with pytest.raises(KeyError, match="unknown node"):
        g.node("N99")


def test_has_node(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    assert g.has_node("N1")
    assert not g.has_node("N99")


def test_neighbors_of_N1(tiny_dir: Path) -> None:
    # N1 connects to N2, N4, N5 in the tiny fixture.
    g = _tiny_graph(tiny_dir)
    dsts = {dst for dst, _ in g.neighbors("N1")}
    assert dsts == {"N2", "N4", "N5"}


def test_neighbors_of_isolated_node_empty(tiny_dir: Path) -> None:
    # Every tiny node has at least one edge; test the contract on a synthetic graph.
    g = Graph([_mk_node("A"), _mk_node("B")], [_mk_road("A", "B")])
    assert list(g.neighbors("A")) == [("B", g.road("A", "B"))]
    assert list(g.neighbors("B")) == []


def test_neighbors_of_unknown_node_yields_nothing(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    assert list(g.neighbors("N99")) == []


def test_road_lookup(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    r = g.road("N1", "N4")
    assert r is not None
    assert r.distance == 284.0
    assert r.speed == 30.0
    # Reverse edge is a separate record
    rev = g.road("N4", "N1")
    assert rev is not None and rev.distance == 284.0
    # Missing edge → None
    assert g.road("H1", "H2") is None


def test_max_speed(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    assert g.max_speed() == 30.0


def test_max_speed_on_empty_graph() -> None:
    g = Graph([], [])
    assert g.max_speed() == 0.0


def test_nodes_iter(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    ids = {n.id for n in g.nodes_iter()}
    assert ids == {"N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "H1", "H2"}


# ---------------------------------------------------------------------------
# Construction edge cases
# ---------------------------------------------------------------------------

def test_duplicate_node_raises() -> None:
    with pytest.raises(ValueError, match="duplicate node id"):
        Graph([_mk_node("A"), _mk_node("A")], [])


def test_duplicate_edge_raises() -> None:
    with pytest.raises(ValueError, match="duplicate edge"):
        Graph(
            [_mk_node("A"), _mk_node("B")],
            [_mk_road("A", "B"), _mk_road("A", "B")],
        )


def test_road_with_unknown_endpoint_is_retained() -> None:
    # Even though the endpoint is unknown, the adjacency entries must exist
    # so that validate() can report the problem.
    g = Graph([_mk_node("A")], [_mk_road("A", "Z")])
    assert ("Z", g.road("A", "Z")) in list(g.neighbors("A"))
    assert g.has_node("Z") is False


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_validate_empty_graph() -> None:
    g = Graph([], [])
    assert g.validate() == ["empty graph"]


def test_validate_clean_graph(tiny_dir: Path) -> None:
    g = _tiny_graph(tiny_dir)
    assert g.validate() == []


def test_validate_flags_unknown_src() -> None:
    g = Graph([_mk_node("A")], [_mk_road("Z", "A")])
    problems = g.validate()
    assert any("unknown source node 'Z'" in p for p in problems)


def test_validate_flags_unknown_dst() -> None:
    g = Graph([_mk_node("A")], [_mk_road("A", "Z")])
    problems = g.validate()
    assert any("unknown destination node 'Z'" in p for p in problems)


def test_validate_flags_both_endpoints() -> None:
    g = Graph([_mk_node("A")], [_mk_road("X", "Y")])
    problems = g.validate()
    assert len(problems) == 2
    assert any("'X'" in p for p in problems)
    assert any("'Y'" in p for p in problems)