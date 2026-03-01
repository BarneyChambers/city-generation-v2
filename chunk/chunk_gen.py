"""Per-chunk city generation using cross-chunk seed architecture.

Each chunk deterministically generates its seed points.  When building the
graph, seeds from the 3x3 neighborhood are collected so roads naturally
cross chunk boundaries without artificial stitching.
"""
from __future__ import annotations

import math
import random
from typing import List, Set, Tuple

import numpy as np

from config import CityConfig
from chunk.chunk_types import CHUNK_SIZE, ChunkData
from chunk.seeding import chunk_rng
from chunk.classification import effective_chunk_density, is_city_chunk
from graph.planar_graph import PlanarGraph
from graph.node import Node
from graph.face import detect_faces
from generation.recursive import (
    Bounds,
    spread_seed_points,
    place_face_nodes,
    split_edges,
)
from generation.edge_creation import connect_edges

_HIGHWAY_SEARCH_DEPTH = 4
_SEED_SALT = 900
_HIGHWAY_MARGIN = 40.0
_SEED_CACHE: dict[tuple[int, int, int, tuple[float, ...]], tuple[tuple[float, float], ...]] = {}
_HIGHWAY_SIDE_CACHE: dict[tuple[int, int, int, float, float, float, int], frozenset[str]] = {}


def _seed_config_signature(config: CityConfig) -> tuple[float, ...]:
    level0 = config.levels[0]
    return (
        float(config.city_probability),
        float(config.inner_city_density_floor),
        float(config.noise_scale),
        float(config.split_number),
        float(level0.clearance),
        float(level0.extension_range[0]),
        float(level0.extension_range[1]),
    )


# =====================================================================
#  Phase 1: deterministic seed generation (no graph, cheap)
# =====================================================================

def generate_chunk_seeds(
    global_seed: int, cx: int, cy: int, config: CityConfig,
) -> list[tuple[float, float]]:
    """Return seed-point positions for chunk (cx, cy).  Deterministic."""
    sig = _seed_config_signature(config)
    key = (global_seed, cx, cy, sig)
    cached = _SEED_CACHE.get(key)
    if cached is not None:
        return list(cached)

    density = effective_chunk_density(
        global_seed,
        cx,
        cy,
        config.city_probability,
        config.noise_scale,
        config.inner_city_density_floor,
    )

    x0 = float(cx * CHUNK_SIZE)
    y0 = float(cy * CHUNK_SIZE)

    if density > 0:
        seeds = _city_seeds(global_seed, cx, cy, config, density, x0, y0)
    else:
        seeds = _highway_seeds(global_seed, cx, cy, config, x0, y0)
    _SEED_CACHE[key] = tuple(seeds)
    return list(_SEED_CACHE[key])


def _city_seeds(
    global_seed: int, cx: int, cy: int,
    config: CityConfig, density: float,
    x0: float, y0: float,
) -> list[tuple[float, float]]:
    rng = chunk_rng(global_seed, _SEED_SALT, cx, cy)
    clearance = config.levels[0].clearance
    ext_range = config.levels[0].extension_range
    margin = clearance * 0.15
    bounds: Bounds = (
        x0 + margin, y0 + margin,
        x0 + CHUNK_SIZE - margin, y0 + CHUNK_SIZE - margin,
    )
    sn = config.split_number * max(0.4, density)
    return spread_seed_points(
        rng, bounds, clearance, ext_range, sn, existing=[], n_seeds=8,
    )


def _highway_seeds(
    global_seed: int, cx: int, cy: int,
    config: CityConfig, x0: float, y0: float,
) -> list[tuple[float, float]]:
    """Place 1-2 highway seeds near edges that face a nearby city."""
    sides = _rural_highway_sides(global_seed, cx, cy, config, _HIGHWAY_SEARCH_DEPTH)
    if not sides:
        return []

    rng = chunk_rng(global_seed, _SEED_SALT, cx, cy)
    seeds: list[tuple[float, float]] = []

    for side in sorted(sides):
        t = rng.uniform(0.35, 0.65)
        if side == "W":
            seeds.append((x0 + _HIGHWAY_MARGIN, y0 + t * CHUNK_SIZE))
        elif side == "E":
            seeds.append((x0 + CHUNK_SIZE - _HIGHWAY_MARGIN, y0 + t * CHUNK_SIZE))
        elif side == "S":
            seeds.append((x0 + t * CHUNK_SIZE, y0 + _HIGHWAY_MARGIN))
        elif side == "N":
            seeds.append((x0 + t * CHUNK_SIZE, y0 + CHUNK_SIZE - _HIGHWAY_MARGIN))

    return seeds


# =====================================================================
#  Phase 2: graph building (uses 3x3 neighborhood seeds)
# =====================================================================

def build_chunk(
    global_seed: int, cx: int, cy: int, config: CityConfig,
) -> ChunkData:
    """Generate the street network for chunk (cx, cy).  Fully deterministic."""
    graph = PlanarGraph()
    x0 = float(cx * CHUNK_SIZE)
    y0 = float(cy * CHUNK_SIZE)
    chunk_bounds: Bounds = (x0, y0, x0 + CHUNK_SIZE, y0 + CHUNK_SIZE)

    own_nodes: list[Node] = []

    for dy in range(-1, 2):
        for dx in range(-1, 2):
            seeds = generate_chunk_seeds(global_seed, cx + dx, cy + dy, config)
            for sx, sy in seeds:
                node = graph.add_node(np.array([sx, sy]))
                if dx == 0 and dy == 0:
                    own_nodes.append(node)

    if not own_nodes:
        return ([], [])

    graph.rebuild_spatial_index()

    level0_cfg = config.levels[0]
    rng = chunk_rng(global_seed, 600, cx, cy)
    edge_rng = random.Random(rng.randint(0, 2**32))
    connect_edges(graph, own_nodes, level0_cfg, config, 0, edge_rng)

    for level_idx in range(1, len(config.levels)):
        prev_cfg = config.levels[level_idx - 1]
        curr_cfg = config.levels[level_idx]

        inner_faces, _ = detect_faces(graph)

        new_split: list[Node] = []
        if prev_cfg.split_distance > 0:
            new_split = split_edges(graph, prev_cfg.split_distance, level_idx - 1)

        face_nodes: list[Node] = []
        for face in inner_faces:
            fp = face.polygon()
            fmin_x, fmax_x = float(fp[:, 0].min()), float(fp[:, 0].max())
            fmin_y, fmax_y = float(fp[:, 1].min()), float(fp[:, 1].max())
            if fmax_x < x0 or fmin_x > x0 + CHUNK_SIZE:
                continue
            if fmax_y < y0 or fmin_y > y0 + CHUNK_SIZE:
                continue
            new = place_face_nodes(graph, face, curr_cfg, rng, chunk_bounds)
            face_nodes.extend(new)

        graph.rebuild_spatial_index()

        candidates = new_split + face_nodes
        if candidates:
            edge_rng = random.Random(rng.randint(0, 2**32))
            connect_edges(graph, candidates, curr_cfg, config, level_idx, edge_rng)

    graph.remove_isolated_nodes()
    return _extract_chunk_data(graph, chunk_bounds)


# =====================================================================
#  Density / city helpers
# =====================================================================

def _chunk_density(
    global_seed: int, cx: int, cy: int,
    noise_scale: float, threshold: float, inner_city_density_floor: float,
) -> float:
    city_probability = 1.0 - threshold
    return effective_chunk_density(
        global_seed,
        cx,
        cy,
        city_probability,
        noise_scale,
        inner_city_density_floor,
    )


def _chunk_is_city(
    global_seed: int, cx: int, cy: int,
    noise_scale: float, threshold: float, inner_city_density_floor: float,
) -> bool:
    city_probability = 1.0 - threshold
    return is_city_chunk(
        global_seed,
        cx,
        cy,
        city_probability,
        noise_scale,
        inner_city_density_floor,
    )


def _rural_highway_sides(
    global_seed: int, cx: int, cy: int,
    config: CityConfig, search_depth: int,
) -> Set[str]:
    threshold = 1.0 - config.city_probability
    ns = config.noise_scale
    floor = config.inner_city_density_floor
    key = (global_seed, cx, cy, float(ns), float(threshold), float(floor), int(search_depth))
    cached = _HIGHWAY_SIDE_CACHE.get(key)
    if cached is not None:
        return set(cached)
    result: Set[str] = set()
    for d in range(1, search_depth + 1):
        if "W" not in result and _chunk_is_city(global_seed, cx - d, cy, ns, threshold, floor):
            result.add("W")
        if "E" not in result and _chunk_is_city(global_seed, cx + d, cy, ns, threshold, floor):
            result.add("E")
        if "S" not in result and _chunk_is_city(global_seed, cx, cy - d, ns, threshold, floor):
            result.add("S")
        if "N" not in result and _chunk_is_city(global_seed, cx, cy + d, ns, threshold, floor):
            result.add("N")
        if len(result) == 4:
            break
    _HIGHWAY_SIDE_CACHE[key] = frozenset(result)
    return result


# =====================================================================
#  Data extraction
# =====================================================================

def _extract_chunk_data(
    graph: PlanarGraph, chunk_bounds: Bounds,
) -> ChunkData:
    """Extract edges where at least one endpoint is within chunk bounds."""
    left, bottom, right, top = chunk_bounds

    def _in(pos: np.ndarray) -> bool:
        return left <= pos[0] <= right and bottom <= pos[1] <= top

    relevant_edges = []
    relevant_node_ids: set[int] = set()
    for e in graph.edges:
        if _in(e.node_a.position) or _in(e.node_b.position):
            relevant_edges.append(e)
            relevant_node_ids.add(e.node_a.id)
            relevant_node_ids.add(e.node_b.id)

    node_index: dict[int, int] = {}
    positions: list[tuple[float, float]] = []
    idx = 0
    for node in graph.nodes:
        if node.id in relevant_node_ids:
            node_index[node.id] = idx
            positions.append((float(node.position[0]), float(node.position[1])))
            idx += 1

    edges: list[tuple[int, int, int]] = []
    for e in relevant_edges:
        a = node_index[e.node_a.id]
        b = node_index[e.node_b.id]
        edges.append((a, b, e.level))

    return (positions, edges)