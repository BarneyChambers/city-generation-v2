"""Build face-neighbor adjacency from detected planar graph faces.

For each pair of neighboring inner faces, records which faces share an
edge and the total shared border length (sum of edge lengths along the
shared boundary).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from graph.face import Face


def build_face_adjacency(
    inner_faces: list[Face],
    outer_face: Optional[Face],
) -> dict[int, list[tuple[int, float]]]:
    """Return adjacency list: face_index -> [(neighbor_index, border_length), ...].

    Only inner faces are indexed (0..len-1).  Edges shared with the outer
    face are ignored (treated as unassigned boundary per the article).
    """
    edge_to_faces: dict[tuple[int, int], list[int]] = {}

    for fi, face in enumerate(inner_faces):
        nodes = face.nodes
        n = len(nodes)
        for i in range(n):
            a_id = nodes[i].id
            b_id = nodes[(i + 1) % n].id
            key = (min(a_id, b_id), max(a_id, b_id))
            edge_to_faces.setdefault(key, []).append(fi)

    adjacency: dict[int, dict[int, float]] = {
        i: {} for i in range(len(inner_faces))
    }

    for (a_id, b_id), face_indices in edge_to_faces.items():
        if len(face_indices) != 2:
            continue
        fi_a, fi_b = face_indices[0], face_indices[1]
        if fi_a == fi_b:
            continue
        edge_len = _node_distance(inner_faces, fi_a, a_id, b_id)
        adjacency[fi_a][fi_b] = adjacency[fi_a].get(fi_b, 0.0) + edge_len
        adjacency[fi_b][fi_a] = adjacency[fi_b].get(fi_a, 0.0) + edge_len

    return {
        fi: list(neighbors.items())
        for fi, neighbors in adjacency.items()
    }


def _node_distance(
    faces: list[Face], face_idx: int, a_id: int, b_id: int,
) -> float:
    """Distance between two nodes identified by id, looked up from face nodes."""
    face = faces[face_idx]
    pos_a = pos_b = None
    for n in face.nodes:
        if n.id == a_id:
            pos_a = n.position
        elif n.id == b_id:
            pos_b = n.position
        if pos_a is not None and pos_b is not None:
            break
    if pos_a is None or pos_b is None:
        return 0.0
    d = pos_b - pos_a
    return float(math.hypot(d[0], d[1]))
