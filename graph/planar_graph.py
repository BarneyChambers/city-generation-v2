from __future__ import annotations

import math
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
        self._edge_cell_size: float = 220.0
        self._edge_grid: dict[tuple[int, int], set[int]] = {}
        self._edge_cells: dict[int, tuple[tuple[int, int], ...]] = {}
        self._edge_by_id: dict[int, Edge] = {}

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
        self._edge_by_id[edge.id] = edge
        node_a.edges.append(edge)
        node_b.edges.append(edge)
        node_a.neighbor_ids.add(node_b.id)
        node_b.neighbor_ids.add(node_a.id)
        self._index_edge(edge)
        return edge

    def remove_edge(self, edge: Edge) -> None:
        self._deindex_edge(edge)
        edge.node_a.edges.remove(edge)
        edge.node_b.edges.remove(edge)
        edge.node_a.neighbor_ids.discard(edge.node_b.id)
        edge.node_b.neighbor_ids.discard(edge.node_a.id)
        self.edges.remove(edge)
        self._edge_by_id.pop(edge.id, None)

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

    def _edge_cell_range(self, pos_a: np.ndarray,
                         pos_b: np.ndarray) -> tuple[int, int, int, int]:
        min_x = min(float(pos_a[0]), float(pos_b[0]))
        max_x = max(float(pos_a[0]), float(pos_b[0]))
        min_y = min(float(pos_a[1]), float(pos_b[1]))
        max_y = max(float(pos_a[1]), float(pos_b[1]))
        size = self._edge_cell_size
        return (
            math.floor(min_x / size),
            math.floor(max_x / size),
            math.floor(min_y / size),
            math.floor(max_y / size),
        )

    def _index_edge(self, edge: Edge) -> None:
        min_cx, max_cx, min_cy, max_cy = self._edge_cell_range(
            edge.node_a.position, edge.node_b.position,
        )
        cells: list[tuple[int, int]] = []
        for cx in range(min_cx, max_cx + 1):
            for cy in range(min_cy, max_cy + 1):
                cell = (cx, cy)
                bucket = self._edge_grid.setdefault(cell, set())
                bucket.add(edge.id)
                cells.append(cell)
        self._edge_cells[edge.id] = tuple(cells)

    def _deindex_edge(self, edge: Edge) -> None:
        cells = self._edge_cells.pop(edge.id, ())
        for cell in cells:
            bucket = self._edge_grid.get(cell)
            if bucket is None:
                continue
            bucket.discard(edge.id)
            if not bucket:
                del self._edge_grid[cell]

    def _candidate_edges(self, pos_a: np.ndarray, pos_b: np.ndarray) -> list[Edge]:
        min_cx, max_cx, min_cy, max_cy = self._edge_cell_range(pos_a, pos_b)
        edge_ids: set[int] = set()
        for cx in range(min_cx, max_cx + 1):
            for cy in range(min_cy, max_cy + 1):
                bucket = self._edge_grid.get((cx, cy))
                if bucket:
                    edge_ids.update(bucket)
        if not edge_ids:
            return []
        return [self._edge_by_id[eid] for eid in edge_ids if eid in self._edge_by_id]

    def edge_crosses_any(self, pos_a: np.ndarray, pos_b: np.ndarray) -> bool:
        """Return True if a hypothetical edge (pos_a -> pos_b) crosses any
        existing edge in the graph."""
        for e in self._candidate_edges(pos_a, pos_b):
            if segments_intersect(pos_a, pos_b,
                                  e.node_a.position, e.node_b.position):
                return True
        return False
