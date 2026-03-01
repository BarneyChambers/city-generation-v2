"""Face (cycle) detection in planar graphs via wall-following.

Each face is a closed polygon formed by edges of the graph.  The algorithm
uses the planar embedding (neighbors sorted CCW by angle) to traverse faces.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from graph.node import Node
from graph.planar_graph import PlanarGraph
from geometry.utils import signed_area


class Face:
    """A face (cycle) in a planar graph."""
    __slots__ = ("nodes",)

    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = nodes

    def polygon(self) -> np.ndarray:
        """Nx2 array of vertex positions."""
        return np.array([n.position for n in self.nodes])

    @property
    def area(self) -> float:
        """Signed area (positive = CCW, negative = CW)."""
        return signed_area(self.polygon())

    def __len__(self) -> int:
        return len(self.nodes)

    def __repr__(self) -> str:
        return f"Face({len(self.nodes)} nodes, area={self.area:.1f})"


def _build_neighbor_map(graph: PlanarGraph) -> dict[int, list[Node]]:
    """For each node, build a CCW-sorted list of neighbor nodes."""
    result: dict[int, list[Node]] = {}
    for node in graph.nodes:
        items: list[tuple[float, Node]] = []
        for e in node.edges:
            other = e.other(node)
            dx = other.position[0] - node.position[0]
            dy = other.position[1] - node.position[1]
            angle = math.atan2(dy, dx)
            items.append((angle, other))
        items.sort(key=lambda x: x[0])
        result[node.id] = [n for _, n in items]
    return result


def _next_in_face(v: Node, u: Node, nbr_map: dict[int, list[Node]]) -> Node:
    """Given arrival at *v* from *u*, return next node *w* in face traversal.

    Finds *u* in v's CCW neighbor list and returns the next entry.
    """
    neighbors = nbr_map[v.id]
    n = len(neighbors)
    for i, nbr in enumerate(neighbors):
        if nbr is u:
            return neighbors[(i + 1) % n]
    return neighbors[0]


def detect_faces(graph: PlanarGraph) -> tuple[list[Face], Optional[Face]]:
    """Find all faces in the planar graph.

    Returns (inner_faces, outer_face).  The outer face has the largest
    absolute area.  Degenerate faces (< 3 nodes) are discarded.
    """
    if not graph.edges:
        return [], None

    nbr_map = _build_neighbor_map(graph)
    visited: set[tuple[int, int]] = set()
    faces: list[Face] = []

    for edge in graph.edges:
        for start_u, start_v in [(edge.node_a, edge.node_b),
                                  (edge.node_b, edge.node_a)]:
            key = (start_u.id, start_v.id)
            if key in visited:
                continue

            face_nodes: list[Node] = []
            u, v = start_u, start_v

            while True:
                visited.add((u.id, v.id))
                face_nodes.append(u)

                w = _next_in_face(v, u, nbr_map)
                u, v = v, w

                if u is start_u and v is start_v:
                    break
                if len(face_nodes) > len(graph.nodes) + 2:
                    break

            if len(face_nodes) >= 3:
                faces.append(Face(face_nodes))

    if not faces:
        return [], None

    outer_idx = max(range(len(faces)), key=lambda i: abs(faces[i].area))
    outer = faces[outer_idx]
    inner = [f for i, f in enumerate(faces) if i != outer_idx]

    return inner, outer