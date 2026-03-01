"""Seed-point spreading and face-filling algorithms.

Provides standalone functions used by the chunk generator:
- spread_seed_points: organic node placement via splitting/spreading
- place_face_nodes: fill faces with nodes organically
- split_edges: subdivide long edges
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from config import LevelConfig
from graph.planar_graph import PlanarGraph
from graph.node import Node
from graph.face import Face
from geometry.utils import point_in_polygon

Bounds = Tuple[float, float, float, float]  # (left, bottom, right, top)


class _SpatialHash:
    def __init__(self, cell_size: float) -> None:
        self.cell_size = max(cell_size, 1e-6)
        self.buckets: dict[tuple[int, int], list[np.ndarray]] = {}

    def _cell(self, pos: np.ndarray) -> tuple[int, int]:
        return (
            math.floor(float(pos[0]) / self.cell_size),
            math.floor(float(pos[1]) / self.cell_size),
        )

    def add(self, pos: np.ndarray) -> None:
        cell = self._cell(pos)
        self.buckets.setdefault(cell, []).append(pos)

    def too_close(self, pos: np.ndarray, clearance: float) -> bool:
        radius = max(1, math.ceil(clearance / self.cell_size))
        cx, cy = self._cell(pos)
        c2 = clearance * clearance
        px, py = float(pos[0]), float(pos[1])
        for ix in range(cx - radius, cx + radius + 1):
            for iy in range(cy - radius, cy + radius + 1):
                for o in self.buckets.get((ix, iy), ()):
                    dx = px - float(o[0])
                    dy = py - float(o[1])
                    if dx * dx + dy * dy < c2:
                        return True
        return False


def spread_seed_points(
    rng: random.Random,
    bounds: Bounds,
    clearance: float,
    ext_range: tuple[float, float],
    split_number: float,
    existing: list[tuple[float, float]],
    n_seeds: int = 8,
) -> list[tuple[float, float]]:
    """Generate seed points using organic spreading.  No graph dependency.

    Returns list of (x, y) positions.  *bounds* is (left, bottom, right, top).
    *existing* positions are used for clearance checking only.
    Initial seeds are distributed broadly across the bounds so the spread
    can reach all edges of the area.
    """
    left, bottom, right, top = bounds
    ext_min, ext_max = ext_range

    spatial = _SpatialHash(clearance)
    for p in existing:
        spatial.add(np.array(p))

    open_list: deque[tuple[np.ndarray, float]] = deque()
    new_positions: list[tuple[float, float]] = []

    pad = clearance * 0.5
    for _ in range(n_seeds):
        sx = rng.uniform(left + pad, right - pad)
        sy = rng.uniform(bottom + pad, top - pad)
        pos = np.array([sx, sy])
        if not spatial.too_close(pos, clearance):
            spatial.add(pos)
            new_positions.append((float(sx), float(sy)))
            open_list.append((pos, split_number))

    while open_list:
        pos, sn = open_list.popleft()

        if sn >= 1:
            spawns = True
        elif sn > 0:
            spawns = rng.random() < sn
        else:
            continue
        if not spawns:
            continue

        for _ in range(rng.randint(10, 16)):
            angle = rng.uniform(0, 2 * math.pi)
            dist = rng.uniform(ext_min, ext_max)
            px = pos[0] + math.cos(angle) * dist
            py = pos[1] + math.sin(angle) * dist

            if px < left or px > right or py < bottom or py > top:
                continue

            cand = np.array([px, py])
            if spatial.too_close(cand, clearance):
                continue

            spatial.add(cand)
            new_positions.append((float(px), float(py)))
            open_list.append((cand, sn - 1))

    return new_positions


def place_face_nodes(
    graph: PlanarGraph,
    face: Face,
    level_cfg: LevelConfig,
    rng: random.Random,
    chunk_bounds: Optional[Bounds] = None,
) -> list[Node]:
    """Place nodes inside a face using organic spreading.

    If *chunk_bounds* is given, only nodes within both the face polygon
    AND the chunk rectangle are accepted.
    """
    poly = face.polygon()
    clearance = level_cfg.clearance
    ext_min = clearance
    ext_max = clearance * 2.0

    spatial = _SpatialHash(clearance)
    for node in graph.nodes:
        spatial.add(node.position)

    open_list: deque[np.ndarray] = deque()
    new_positions: list[np.ndarray] = []

    centroid = poly.mean(axis=0)
    if (_in_bounds(centroid, chunk_bounds)
            and point_in_polygon(centroid, poly)
            and not spatial.too_close(centroid, clearance)):
        open_list.append(centroid)
        spatial.add(centroid)
        new_positions.append(centroid)

    n_verts = len(poly)
    for i in range(n_verts):
        mid = (poly[i] + poly[(i + 1) % n_verts]) * 0.5
        if (_in_bounds(mid, chunk_bounds)
                and point_in_polygon(mid, poly)
                and not spatial.too_close(mid, clearance)):
            open_list.append(mid)
            spatial.add(mid)
            new_positions.append(mid)

    while open_list:
        pos = open_list.popleft()
        for _ in range(rng.randint(10, 16)):
            angle = rng.uniform(0, 2 * math.pi)
            dist = rng.uniform(ext_min, ext_max)
            cand = pos + np.array([math.cos(angle) * dist,
                                   math.sin(angle) * dist])

            if not _in_bounds(cand, chunk_bounds):
                continue
            if not point_in_polygon(cand, poly):
                continue
            if spatial.too_close(cand, clearance):
                continue

            spatial.add(cand)
            new_positions.append(cand)
            open_list.append(cand)

    return [graph.add_node(p) for p in new_positions]


def split_edges(
    graph: PlanarGraph,
    split_distance: float,
    level: int,
) -> list[Node]:
    """Split long edges into segments, adding midpoint nodes."""
    edges_to_split = [e for e in graph.edges if e.level == level]
    new_nodes: list[Node] = []

    for edge in edges_to_split:
        length = edge.length
        if length < split_distance * 1.5:
            continue

        n_segments = max(2, math.ceil(length / split_distance))
        a_pos = edge.node_a.position
        b_pos = edge.node_b.position

        mid_nodes: list[Node] = []
        for i in range(1, n_segments):
            t = i / n_segments
            pos = a_pos + t * (b_pos - a_pos)
            mid = graph.add_node(pos)
            mid_nodes.append(mid)

        graph.remove_edge(edge)

        chain = [edge.node_a] + mid_nodes + [edge.node_b]
        for i in range(len(chain) - 1):
            graph.add_edge(chain[i], chain[i + 1], level=level)

        new_nodes.extend(mid_nodes)

    return new_nodes


# ---------------------------------------------------------------------------

def _too_close(pos: np.ndarray, others: list[np.ndarray],
               clearance: float) -> bool:
    c2 = clearance * clearance
    px, py = pos[0], pos[1]
    for o in others:
        dx = px - o[0]
        dy = py - o[1]
        if dx * dx + dy * dy < c2:
            return True
    return False


def _in_bounds(pos: np.ndarray, bounds: Optional[Bounds]) -> bool:
    """Check if *pos* is inside *bounds*.  None means unbounded."""
    if bounds is None:
        return True
    left, bottom, right, top = bounds
    return left <= pos[0] <= right and bottom <= pos[1] <= top