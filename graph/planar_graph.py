from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree

from graph.node import Node
from graph.edge import Edge
from geometry.utils import segments_intersect


class PlanarGraph:
    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.edges: list[Edge] = []
        self._next_node_id: int = 0
        self._next_edge_id: int = 0
        self._kdtree: KDTree | None = None
        self._positions_cache: np.ndarray | None = None

    # ---- node operations ----

    def add_node(self, position: np.ndarray,
                 split_number: float = 0.0) -> Node:
        node = Node(self._next_node_id, position, split_number)
        self._next_node_id += 1
        self.nodes.append(node)
        self._kdtree = None  # invalidate
        return node

    def remove_node(self, node: Node) -> None:
        for e in list(node.edges):
            self.remove_edge(e)
        self.nodes.remove(node)
        self._kdtree = None

    def remove_isolated_nodes(self) -> int:
        isolated = [n for n in self.nodes if n.degree == 0]
        for n in isolated:
            self.nodes.remove(n)
        if isolated:
            self._kdtree = None
        return len(isolated)

    # ---- edge operations ----

    def add_edge(self, node_a: Node, node_b: Node, level: int = 0) -> Edge:
        edge = Edge(self._next_edge_id, node_a, node_b, level)
        self._next_edge_id += 1
        self.edges.append(edge)
        node_a.edges.append(edge)
        node_b.edges.append(edge)
        return edge

    def remove_edge(self, edge: Edge) -> None:
        edge.node_a.edges.remove(edge)
        edge.node_b.edges.remove(edge)
        self.edges.remove(edge)

    # ---- spatial queries ----

    def rebuild_spatial_index(self) -> None:
        if not self.nodes:
            self._kdtree = None
            self._positions_cache = None
            return
        self._positions_cache = np.array([n.position for n in self.nodes])
        self._kdtree = KDTree(self._positions_cache)

    def _ensure_index(self) -> None:
        if self._kdtree is None:
            self.rebuild_spatial_index()

    def get_nodes_in_radius(self, position: np.ndarray,
                            radius: float) -> list[Node]:
        self._ensure_index()
        if self._kdtree is None:
            return []
        indices = self._kdtree.query_ball_point(position, radius)
        return [self.nodes[i] for i in indices]

    def get_nearest_node(self, position: np.ndarray) -> Node | None:
        self._ensure_index()
        if self._kdtree is None:
            return None
        _, idx = self._kdtree.query(position)
        return self.nodes[idx]

    def is_too_close(self, position: np.ndarray, clearance: float) -> bool:
        """Return True if *position* is within *clearance* of any existing node."""
        self._ensure_index()
        if self._kdtree is None:
            return False
        indices = self._kdtree.query_ball_point(position, clearance)
        return len(indices) > 0

    # ---- crossing check ----

    def edge_crosses_any(self, pos_a: np.ndarray, pos_b: np.ndarray) -> bool:
        """Return True if a hypothetical edge (pos_a -> pos_b) crosses any
        existing edge in the graph."""
        for e in self.edges:
            if segments_intersect(pos_a, pos_b,
                                  e.node_a.position, e.node_b.position):
                return True
        return False
