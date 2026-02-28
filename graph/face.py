from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from graph.node import Node
from graph.planar_graph import PlanarGraph
from geometry.utils import signed_area


@dataclass
class Face:
    nodes: list[Node]
    is_outer: bool = False

    @property
    def polygon(self) -> np.ndarray:
        return np.array([n.position for n in self.nodes])

    @property
    def area(self) -> float:
        return abs(signed_area(self.polygon))


def find_faces(graph: PlanarGraph) -> list[Face]:
    """Find all faces of the planar graph using the wall-following algorithm.

    For each node, neighbors are sorted by angle (atan2).  We traverse
    directed half-edges, always taking the *next clockwise* neighbor at
    each intersection, which traces out face boundaries.
    """
    if not graph.edges:
        return []

    # Pre-compute angle-sorted adjacency for every node.
    sorted_neighbors: dict[int, list[Node]] = {}
    for node in graph.nodes:
        if node.degree == 0:
            continue
        nbrs = node.neighbors()
        nbrs.sort(key=lambda nb: math.atan2(
            nb.position[1] - node.position[1],
            nb.position[0] - node.position[0],
        ))
        sorted_neighbors[node.id] = nbrs

    # Build the set of directed half-edges still to be consumed.
    remaining: set[tuple[int, int]] = set()
    for e in graph.edges:
        remaining.add((e.node_a.id, e.node_b.id))
        remaining.add((e.node_b.id, e.node_a.id))

    node_map: dict[int, Node] = {n.id: n for n in graph.nodes}

    faces: list[Face] = []

    while remaining:
        start_a, start_b = next(iter(remaining))
        cycle_ids: list[int] = [start_a]
        prev_id = start_a
        cur_id = start_b

        safety = len(remaining) + 2
        while True:
            cycle_ids.append(cur_id)
            key = (prev_id, cur_id)
            remaining.discard(key)

            if cur_id == start_a and prev_id != start_a:
                # We might have closed back to start — but check that the
                # *directed* edge back is the same one we started on.
                if len(cycle_ids) >= 3 and cycle_ids[-1] == start_a:
                    break

            nbrs = sorted_neighbors.get(cur_id, [])
            if not nbrs:
                break  # dead end (shouldn't happen in a connected graph)

            # Find where prev_id sits in cur_id's sorted neighbor list and
            # pick the *next* neighbor clockwise (i.e. previous in the
            # CCW-sorted list, which corresponds to the "rightmost turn").
            idx = _index_of_neighbor(nbrs, prev_id)
            # The next CW neighbor = the one *before* prev in the CCW list.
            next_nbr = nbrs[(idx - 1) % len(nbrs)]

            prev_id = cur_id
            cur_id = next_nbr.id

            safety -= 1
            if safety <= 0:
                break  # avoid infinite loops from malformed graphs

        if len(cycle_ids) >= 4 and cycle_ids[0] == cycle_ids[-1]:
            face_nodes = [node_map[nid] for nid in cycle_ids[:-1]]
            faces.append(Face(nodes=face_nodes))

    # Identify the outer face — it has the largest area (and negative
    # signed area when the boundary is CW).
    if faces:
        outer_idx = max(range(len(faces)), key=lambda i: faces[i].area)
        faces[outer_idx].is_outer = True

    return faces


def _index_of_neighbor(sorted_nbrs: list[Node], target_id: int) -> int:
    for i, n in enumerate(sorted_nbrs):
        if n.id == target_id:
            return i
    return 0
