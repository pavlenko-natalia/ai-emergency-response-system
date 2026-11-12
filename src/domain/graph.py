"""Directed city graph and referential-integrity validation.

The graph is a thin read-only view over parsed `Node` / `Road` records with
fast lookups. It does not perform pathfinding (that is Stage 7) and does not
compute costs (Stage 6); it only exposes topology.

Design notes
------------
* Adjacency is keyed by every ``Node.id`` (with empty lists for isolated nodes)
  and by every ``Road.src``, so a road referencing an unknown node still
  appears in ``neighbors()`` — the resulting inconsistency is reported by
  :meth:`Graph.validate` rather than silently dropped.
* ``road(src, dst)`` returns ``None`` when the directed edge is absent; there
  is at most one ``Road`` per ``(src, dst)`` pair (Stage 2 enforces this).
* Nodes and roads are copied into the graph (defensive) but are not mutated.
"""
from __future__ import annotations

from collections.abc import Iterator

from src.domain.entities import Node, Road


class Graph:
    """Directed graph over city nodes with typed edge lookups."""

    __slots__ = ("_nodes_by_id", "_adjacency", "_edges", "_max_speed")

    def __init__(self, nodes: list[Node], roads: list[Road]) -> None:
        self._nodes_by_id: dict[str, Node] = {}
        for n in nodes:
            if n.id in self._nodes_by_id:
                raise ValueError(f"duplicate node id {n.id!r}")
            self._nodes_by_id[n.id] = n

        self._adjacency: dict[str, list[tuple[str, Road]]] = {
            node_id: [] for node_id in self._nodes_by_id
        }
        self._edges: dict[tuple[str, str], Road] = {}
        for r in roads:
            key = (r.src, r.dst)
            if key in self._edges:
                raise ValueError(f"duplicate edge {key!r}")
            self._edges[key] = r
            # Ensure adjacency has an entry even for unknown endpoints so
            # neighbors() is total; validate() will report the problem.
            self._adjacency.setdefault(r.src, []).append((r.dst, r))
            self._adjacency.setdefault(r.dst, [])

        self._max_speed = max((r.speed for r in roads), default=0.0)

    # -- lookups -----------------------------------------------------------

    def node(self, node_id: str) -> Node:
        try:
            return self._nodes_by_id[node_id]
        except KeyError as e:
            raise KeyError(f"unknown node {node_id!r}") from e

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes_by_id

    def road(self, src: str, dst: str) -> Road | None:
        return self._edges.get((src, dst))

    def neighbors(self, node_id: str) -> Iterator[tuple[str, Road]]:
        """Yield ``(dst, road)`` for every outgoing edge of ``node_id``.

        Yields nothing for an unknown ``node_id`` — callers normally guard with
        :meth:`has_node` or :meth:`validate`.
        """
        yield from self._adjacency.get(node_id, ())

    def nodes_iter(self) -> Iterator[Node]:
        yield from self._nodes_by_id.values()

    def nodes_count(self) -> int:
        return len(self._nodes_by_id)

    def edges_count(self) -> int:
        return len(self._edges)

    def max_speed(self) -> float:
        return self._max_speed

    # -- validation --------------------------------------------------------

    def validate(self) -> list[str]:
        """Return a list of graph-internal problems (empty if all good).

        Covers only topology; cross-references to incidents/responders live in
        :func:`src.io.loader.build_scenario`.
        """
        problems: list[str] = []
        if not self._nodes_by_id:
            problems.append("empty graph")
        for (src, dst) in self._edges:
            if src not in self._nodes_by_id:
                problems.append(f"road references unknown source node {src!r}")
            if dst not in self._nodes_by_id:
                problems.append(f"road references unknown destination node {dst!r}")
        return problems