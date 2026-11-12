"""Graph search: Uniform-Cost Search (Dijkstra) and A*.

Both routers share the same skeleton:
  * heap of ``(priority, counter, node)`` with a monotonic counter for
    deterministic tie-breaking,
  * closed set (the graph has cycles; never re-expand a node),
  * ``None``-aware edge costs from :class:`EdgeCostModel` (impassable edges
    are simply skipped).

UCS uses priority ``g``; A* uses ``g + h`` where ``h`` is the Euclidean
heuristic scaled by the graph's ``max_speed``.

Heuristic admissibility relies on
``road.distance >= euclidean(road.src, road.dst)`` for every road.
This is a physical assumption (roads are rarely shorter than straight
lines). :class:`AStarRouter` checks it once at construction time; if it is
violated, the heuristic is disabled (``h ≡ 0``) and A* degrades to UCS —
still optimal, still correct, just slower. A warning is logged so the
report can surface the violation.
"""
from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from typing import Protocol

from src.domain.graph import Graph
from src.planning.travel_time import EdgeCostModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Route:
    """A concrete path from a source to a destination.

    ``path`` is treated as read-only by convention (frozen dataclass with a
    mutable list field; do not append to it). The Stage 13 writer serialises
    it directly as a JSON array.
    """

    path: list[str]
    total_time: float
    total_distance: float


class Router(Protocol):
    """Structural type for routers; used by Stage 8 and Stage 9."""

    def route(
        self, src: str, dst: str, cost: EdgeCostModel
    ) -> Route | None: ...


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _reconstruct_path(parent: dict[str, str], src: str, dst: str) -> list[str]:
    """Walk backpointers from ``dst`` to ``src``; reverse to forward order.

    ``parent[src]`` must be ``src`` (routers initialise it that way). The loop
    exits *before* dereferencing ``parent[src]``, so the self-reference never
    triggers a cycle.
    """
    path = [dst]
    while path[-1] != src:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def _path_distance(graph: Graph, path: list[str]) -> float:
    """Sum of road distances along ``path`` (consecutive pairs must be edges)."""
    total = 0.0
    for i in range(len(path) - 1):
        road = graph.road(path[i], path[i + 1])
        if road is None:
            raise RuntimeError(
                f"_path_distance: non-adjacent nodes in path: "
                f"{path[i]!r} -> {path[i + 1]!r}"
            )
        total += road.distance
    return total


# ---------------------------------------------------------------------------
# Uniform-Cost Search
# ---------------------------------------------------------------------------

class UcsRouter:
    """Uniform-Cost Search (= Dijkstra for non-negative edge costs)."""

    def __init__(self, graph: Graph) -> None:
        self._graph = graph
        self.last_expansions: int = 0

    def route(self, src: str, dst: str, cost: EdgeCostModel) -> Route | None:
        self.last_expansions = 0

        if src == dst:
            return Route(path=[src], total_time=0.0, total_distance=0.0)
        if not self._graph.has_node(src) or not self._graph.has_node(dst):
            return None

        dist: dict[str, float] = {src: 0.0}
        parent: dict[str, str] = {src: src}
        counter = 0
        heap: list[tuple[float, int, str]] = [(0.0, counter, src)]
        closed: set[str] = set()

        while heap:
            g, _, node = heapq.heappop(heap)
            if node in closed:
                continue
            closed.add(node)
            self.last_expansions += 1

            if node == dst:
                path = _reconstruct_path(parent, src, dst)
                return Route(
                    path=path,
                    total_time=g,
                    total_distance=_path_distance(self._graph, path),
                )

            for neighbor, _road in self._graph.neighbors(node):
                if neighbor in closed:
                    continue
                edge = cost.edge_cost(node, neighbor)
                if edge is None:
                    continue
                candidate = g + edge
                if neighbor not in dist or candidate < dist[neighbor]:
                    dist[neighbor] = candidate
                    parent[neighbor] = node
                    counter += 1
                    heapq.heappush(heap, (candidate, counter, neighbor))

        return None


# ---------------------------------------------------------------------------
# A*
# ---------------------------------------------------------------------------

class AStarRouter:
    """A* with Euclidean/max-speed heuristic (admissible, consistent)."""

    def __init__(self, graph: Graph) -> None:
        self._graph = graph
        self._heuristic_enabled = self._check_heuristic_admissible()
        self.last_expansions: int = 0

    # -- heuristic --------------------------------------------------------

    def heuristic(self, node_id: str, dst: str) -> float:
        """Estimated remaining cost from ``node_id`` to ``dst`` (seconds).

        Returns ``0.0`` if the heuristic is disabled (see module docstring).
        Public so the admissibility test can query it directly.
        """
        if not self._heuristic_enabled:
            return 0.0
        a = self._graph.node(node_id)
        b = self._graph.node(dst)
        return math.hypot(a.x - b.x, a.y - b.y) / self._graph.max_speed()

    def _check_heuristic_admissible(self) -> bool:
        """Verify ``road.distance >= euclidean(src, dst)`` for every edge.

        If any road violates it, the Euclidean heuristic can overestimate and
        A* may return suboptimal paths. Disable rather than silently mislead.
        """
        if self._graph.max_speed() <= 0.0:
            logger.warning(
                "A*: graph.max_speed() <= 0; disabling heuristic "
                "(A* degenerates to UCS)"
            )
            return False
        for node in self._graph.nodes_iter():
            for neighbor_id, road in self._graph.neighbors(node.id):
                neighbor = self._graph.node(neighbor_id)
                euclid = math.hypot(
                    node.x - neighbor.x, node.y - neighbor.y
                )
                if road.distance + 1e-6 < euclid:
                    logger.warning(
                        "A*: road %r->%r distance %.3f < euclidean %.3f; "
                        "disabling heuristic (A* degenerates to UCS)",
                        node.id, neighbor_id, road.distance, euclid,
                    )
                    return False
        return True

    # -- search -----------------------------------------------------------

    def route(self, src: str, dst: str, cost: EdgeCostModel) -> Route | None:
        self.last_expansions = 0

        if src == dst:
            return Route(path=[src], total_time=0.0, total_distance=0.0)
        if not self._graph.has_node(src) or not self._graph.has_node(dst):
            return None

        dist: dict[str, float] = {src: 0.0}
        parent: dict[str, str] = {src: src}
        counter = 0
        heap: list[tuple[float, float, int, str]] = [
            (self.heuristic(src, dst), 0.0, counter, src)
        ]
        closed: set[str] = set()

        while heap:
            _, g, _, node = heapq.heappop(heap)
            if node in closed:
                continue
            closed.add(node)
            self.last_expansions += 1

            if node == dst:
                path = _reconstruct_path(parent, src, dst)
                return Route(
                    path=path,
                    total_time=g,
                    total_distance=_path_distance(self._graph, path),
                )

            for neighbor, _road in self._graph.neighbors(node):
                if neighbor in closed:
                    continue
                edge = cost.edge_cost(node, neighbor)
                if edge is None:
                    continue
                candidate = g + edge
                if neighbor not in dist or candidate < dist[neighbor]:
                    dist[neighbor] = candidate
                    parent[neighbor] = node
                    counter += 1
                    heapq.heappush(
                        heap,
                        (candidate + self.heuristic(neighbor, dst),
                         candidate, counter, neighbor),
                    )

        return None