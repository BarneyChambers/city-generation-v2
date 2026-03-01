from __future__ import annotations

import math
import random

import numpy as np

from config import LevelConfig, CityConfig
from graph.node import Node
from graph.planar_graph import PlanarGraph
from geometry.utils import angle_between_vectors, normalize


def connect_edges(
    graph: PlanarGraph,
    candidate_nodes: list[Node],
    level_cfg: LevelConfig,
    city_cfg: CityConfig,
    level: int,
    rng: random.Random,
) -> int:
    """Try to connect *candidate_nodes* with edges. Returns count of edges created."""
    order = list(candidate_nodes)
    rng.shuffle(order)
    created = 0
    for node in order:
        if node.degree >= city_cfg.max_degree:
            continue
        n = _create_street(graph, node, level_cfg, city_cfg, level, rng)
        created += n
    return created


def _create_street(
    graph: PlanarGraph,
    start: Node,
    level_cfg: LevelConfig,
    city_cfg: CityConfig,
    level: int,
    rng: random.Random,
) -> int:
    """Grow a street from *start*, returning the number of new edges."""
    direction = _random_direction(rng)
    current = start
    created = 0

    for _ in range(50):
        best = _pick_best_node(graph, current, direction, level_cfg, city_cfg)
        if best is None:
            break

        graph.add_edge(current, best, level=level)
        created += 1

        new_dir = normalize(best.position - current.position)
        direction = new_dir
        current = best

        if current.degree >= city_cfg.max_degree:
            break

    return created


def _pick_best_node(
    graph: PlanarGraph,
    origin: Node,
    direction: np.ndarray,
    level_cfg: LevelConfig,
    city_cfg: CityConfig,
) -> Node | None:
    """Evaluate all candidate nodes within connection_radius and return the best one."""
    candidates = graph.get_nodes_in_radius(origin.position, level_cfg.connection_radius)
    best_node: Node | None = None
    best_score = -1e18

    for cand in candidates:
        if cand is origin:
            continue
        if cand.degree >= city_cfg.max_degree:
            continue
        if origin.is_connected_to(cand):
            continue
        if _would_create_triangle(origin, cand):
            continue
        if not _check_angles(origin, cand, city_cfg.min_angle):
            continue
        if graph.edge_crosses_any(origin.position, cand.position):
            continue

        score = _score_candidate(origin, cand, direction, level_cfg.connection_radius)
        if best_node is None or score > best_score:
            best_node = cand
            best_score = score
        elif abs(score - best_score) <= 1e-12 and cand.id < best_node.id:
            # Tie-break by node id for deterministic best-candidate selection.
            best_node = cand

    return best_node


def _would_create_triangle(a: Node, b: Node) -> bool:
    if not a.neighbor_ids or not b.neighbor_ids:
        return False
    return bool(a.neighbor_ids.intersection(b.neighbor_ids))


def _check_angles(origin: Node, candidate: Node, min_angle: float) -> bool:
    edge_vec = candidate.position - origin.position

    for e in origin.edges:
        other = e.other(origin)
        existing_vec = other.position - origin.position
        angle = angle_between_vectors(edge_vec, existing_vec)
        if angle < min_angle:
            return False

    rev_vec = origin.position - candidate.position
    for e in candidate.edges:
        other = e.other(candidate)
        existing_vec = other.position - candidate.position
        angle = angle_between_vectors(rev_vec, existing_vec)
        if angle < min_angle:
            return False

    return True


def _score_candidate(
    origin: Node,
    candidate: Node,
    direction: np.ndarray,
    connection_radius: float,
) -> float:
    vec = candidate.position - origin.position
    dist = math.hypot(vec[0], vec[1])
    if dist < 1e-9:
        return -1e9

    unit = vec / dist
    alignment = float(np.dot(unit, direction))

    distance_score = 1.0 - (dist / connection_radius)

    return 0.7 * alignment + 0.3 * distance_score


def _random_direction(rng: random.Random) -> np.ndarray:
    angle = rng.uniform(0, 2 * math.pi)
    return np.array([math.cos(angle), math.sin(angle)])
