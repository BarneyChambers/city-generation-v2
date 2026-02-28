from __future__ import annotations

import math
from collections import deque

import numpy as np

from config import LevelConfig
from graph.node import Node
from graph.planar_graph import PlanarGraph
from geometry.utils import point_in_polygon


def _generate_candidates(
    position: np.ndarray,
    level_cfg: LevelConfig,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate candidate positions around *position* at random angles."""
    n = level_cfg.num_candidates
    angles = rng.uniform(0, 2 * math.pi, size=n)
    distances = rng.uniform(level_cfg.extension_min, level_cfg.extension_max, size=n)
    return [
        position + np.array([math.cos(a) * d, math.sin(a) * d])
        for a, d in zip(angles, distances)
    ]


def generate_nodes_around_seeds(
    graph: PlanarGraph,
    seeds: list[tuple[np.ndarray, float]],
    level_cfg: LevelConfig,
    rng: np.random.Generator,
) -> list[Node]:
    """Expand nodes outward from *seeds* using split numbers.

    *seeds* is a list of (position, split_number) tuples.
    Returns the list of newly created nodes.
    """
    new_nodes: list[Node] = []
    open_list: deque[Node] = deque()

    for pos, sn in seeds:
        node = graph.add_node(pos, split_number=sn)
        new_nodes.append(node)
        open_list.append(node)

    graph.rebuild_spatial_index()

    while open_list:
        current = open_list.popleft()
        sn = current.split_number

        should_split = False
        if sn >= 1.0:
            should_split = True
        elif sn > 0.0:
            should_split = rng.random() < sn

        if not should_split:
            continue

        candidates = _generate_candidates(current.position, level_cfg, rng)
        for cpos in candidates:
            if graph.is_too_close(cpos, level_cfg.clearance):
                continue
            child_sn = max(sn - 1.0, 0.0)
            child = graph.add_node(cpos, split_number=child_sn)
            new_nodes.append(child)
            open_list.append(child)
            graph.rebuild_spatial_index()

    return new_nodes


def generate_nodes_in_boundary(
    graph: PlanarGraph,
    boundary_polygon: np.ndarray,
    level_cfg: LevelConfig,
    rng: np.random.Generator,
    seed_points: list[np.ndarray] | None = None,
) -> list[Node]:
    """Fill *boundary_polygon* (Nx2) with nodes.

    If *seed_points* is None the centroid of the polygon is used as the
    starting point.  Returns the list of newly created nodes.
    """
    new_nodes: list[Node] = []
    open_list: deque[Node] = deque()

    if seed_points is None:
        centroid = boundary_polygon.mean(axis=0)
        if point_in_polygon(centroid, boundary_polygon):
            seed_points = [centroid]
        else:
            seed_points = [boundary_polygon[0]]

    for sp in seed_points:
        if not graph.is_too_close(sp, level_cfg.clearance):
            node = graph.add_node(sp)
            new_nodes.append(node)
            open_list.append(node)

    graph.rebuild_spatial_index()

    while open_list:
        current = open_list.popleft()
        candidates = _generate_candidates(current.position, level_cfg, rng)
        for cpos in candidates:
            if not point_in_polygon(cpos, boundary_polygon):
                continue
            if graph.is_too_close(cpos, level_cfg.clearance):
                continue
            child = graph.add_node(cpos)
            new_nodes.append(child)
            open_list.append(child)
            graph.rebuild_spatial_index()

    return new_nodes
