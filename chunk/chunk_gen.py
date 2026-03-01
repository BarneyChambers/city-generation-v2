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
from zoning.assign import assign_zones
from zoning.zone_types import ZoneType

_HIGHWAY_SEARCH_DEPTH = 4
_SEED_SALT = 900
_HIGHWAY_MARGIN = 40.0
_COVERAGE_SAMPLE_GRID = 12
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
    # At high city probabilities, keep full generation complexity so
    # \"city everywhere\" settings actually increase coverage.
    sn = config.split_number * max(0.4, density)
    n_seeds = 8
    return spread_seed_points(
        rng, bounds, clearance, ext_range, sn, existing=[], n_seeds=n_seeds,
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
        return ([], [], [])

    graph.rebuild_spatial_index()

    level0_cfg = config.levels[0]
    rng = chunk_rng(global_seed, 600, cx, cy)
    edge_rng = random.Random(rng.randint(0, 2**32))
    connect_edges(graph, own_nodes, level0_cfg, config, 0, edge_rng)
    _repair_city_coverage(graph, chunk_bounds, level0_cfg, config, rng)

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

    _bridge_graph_components(graph, level0_cfg, config, rng)
    graph.remove_isolated_nodes()

    zone_rng = random.Random(rng.randint(0, 2**32))
    final_inner, final_outer = detect_faces(graph)
    chunk_center = (x0 + CHUNK_SIZE * 0.5, y0 + CHUNK_SIZE * 0.5)
    chunk_radius = CHUNK_SIZE * 0.5 * math.sqrt(2.0)
    zone_map = assign_zones(
        final_inner, final_outer, chunk_center, chunk_radius, zone_rng,
    )

    return _extract_chunk_data(graph, chunk_bounds, final_inner, zone_map)


def _repair_city_coverage(
    graph: PlanarGraph,
    chunk_bounds: Bounds,
    level0_cfg,
    config: CityConfig,
    rng: random.Random,
) -> None:
    """Inject extra seeds into uncovered regions for max-density city settings."""
    if config.city_probability < 0.85 or config.inner_city_density_floor < 0.80:
        return

    target_coverage = 0.92
    max_iterations = 3
    max_additions_per_iter = 20

    for _ in range(max_iterations):
        uncovered, coverage = _uncovered_sample_points(
            graph, chunk_bounds, level0_cfg.clearance,
        )
        if coverage >= target_coverage or not uncovered:
            break

        rng.shuffle(uncovered)
        left, bottom, right, top = chunk_bounds
        margin = level0_cfg.clearance * 0.3
        new_nodes: list[Node] = []
        for px, py in uncovered:
            if len(new_nodes) >= max_additions_per_iter:
                break

            jitter = level0_cfg.clearance * 0.25
            cx = float(np.clip(px + rng.uniform(-jitter, jitter), left + margin, right - margin))
            cy = float(np.clip(py + rng.uniform(-jitter, jitter), bottom + margin, top - margin))
            cand = np.array([cx, cy], dtype=np.float64)
            if graph.is_too_close(cand, level0_cfg.clearance * 0.75):
                continue
            new_nodes.append(graph.add_node(cand))

        if not new_nodes:
            break

        graph.rebuild_spatial_index()
        edge_rng = random.Random(rng.randint(0, 2**32))
        connect_edges(graph, new_nodes, level0_cfg, config, 0, edge_rng)
        graph.rebuild_spatial_index()


def _bridge_graph_components(
    graph: PlanarGraph,
    level0_cfg,
    config: CityConfig,
    rng: random.Random,
) -> None:
    """Connect nearby disconnected components to reduce 'mini-city islands'."""
    id_to_node = {n.id: n for n in graph.nodes}
    unseen = set(id_to_node.keys())
    components: list[list[Node]] = []

    while unseen:
        seed_id = min(unseen)
        queue = [seed_id]
        unseen.remove(seed_id)
        comp_ids: list[int] = []
        while queue:
            nid = queue.pop()
            comp_ids.append(nid)
            node = id_to_node[nid]
            for nb_id in node.neighbor_ids:
                if nb_id in unseen:
                    unseen.remove(nb_id)
                    queue.append(nb_id)
        components.append([id_to_node[nid] for nid in comp_ids])

    if len(components) <= 1:
        return

    components.sort(key=lambda c: len(c), reverse=True)
    anchor_nodes = list(components[0])
    anchor_ids = {n.id for n in anchor_nodes}
    max_bridge_dist = max(level0_cfg.connection_radius * 2.5, level0_cfg.clearance * 3.0)
    bridges_added = 0
    max_bridges = 24

    for comp in components[1:]:
        if bridges_added >= max_bridges:
            break
        best_pair: tuple[Node, Node] | None = None
        best_d2 = float("inf")

        for a in comp:
            if a.degree >= config.max_degree:
                continue
            ax, ay = float(a.position[0]), float(a.position[1])
            for b in anchor_nodes:
                if b.degree >= config.max_degree:
                    continue
                if b.id in a.neighbor_ids:
                    continue
                dx = ax - float(b.position[0])
                dy = ay - float(b.position[1])
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_pair = (a, b)

        if best_pair is None:
            continue
        if best_d2 > max_bridge_dist * max_bridge_dist:
            continue

        a, b = best_pair
        if graph.edge_crosses_any(a.position, b.position):
            continue
        graph.add_edge(a, b, level=0)
        bridges_added += 1

        for n in comp:
            if n.id not in anchor_ids:
                anchor_ids.add(n.id)
                anchor_nodes.append(n)


def _uncovered_sample_points(
    graph: PlanarGraph,
    chunk_bounds: Bounds,
    clearance: float,
) -> tuple[list[tuple[float, float]], float]:
    """Return uncovered sample points and estimated node coverage ratio."""
    left, bottom, right, top = chunk_bounds
    w = right - left
    h = top - bottom
    step_x = w / _COVERAGE_SAMPLE_GRID
    step_y = h / _COVERAGE_SAMPLE_GRID
    check_radius = clearance * 1.2

    uncovered: list[tuple[float, float]] = []
    total = 0
    covered = 0
    for gy in range(_COVERAGE_SAMPLE_GRID):
        for gx in range(_COVERAGE_SAMPLE_GRID):
            px = left + (gx + 0.5) * step_x
            py = bottom + (gy + 0.5) * step_y
            total += 1
            nearby = graph.get_nodes_in_radius(np.array([px, py]), check_radius)
            if nearby:
                covered += 1
            else:
                uncovered.append((px, py))

    coverage = (covered / total) if total > 0 else 1.0
    return uncovered, coverage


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
    graph: PlanarGraph,
    chunk_bounds: Bounds,
    inner_faces: list | None = None,
    zone_map: dict | None = None,
) -> ChunkData:
    """Extract edges and zone polygons within chunk bounds."""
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

    zones: list[tuple[int, list[tuple[float, float]]]] = []
    if inner_faces:
        zone_map_safe = zone_map or {}
        for fi, face in enumerate(inner_faces):
            poly = face.polygon()
            if not _face_has_local_road_grain(poly):
                continue
            centroid = poly.mean(axis=0)
            centroid_in = (
                left <= centroid[0] <= right
                and bottom <= centroid[1] <= top
            )
            inside_count = sum(
                1 for p in poly
                if left <= p[0] <= right and bottom <= p[1] <= top
            )
            inside_ratio = inside_count / max(1, len(poly))
            owner_cx = math.floor(float(centroid[0]) / CHUNK_SIZE)
            owner_cy = math.floor(float(centroid[1]) / CHUNK_SIZE)
            is_owner_chunk = (
                owner_cx == math.floor(left / CHUNK_SIZE)
                and owner_cy == math.floor(bottom / CHUNK_SIZE)
            )
            # Include own chunk faces and meaningful overlaps.
            if not (is_owner_chunk or centroid_in or inside_ratio >= 0.20):
                continue
            zone_type = zone_map_safe.get(fi, ZoneType.MED_RES)
            pts = [(float(p[0]), float(p[1])) for p in poly]
            zones.append((int(zone_type), pts))

    return (positions, edges, zones)


def _face_has_local_road_grain(poly: np.ndarray) -> bool:
    """Heuristic gate: skip zoning for large/coarse faces.

    We use boundary complexity as a cheap proxy for local road detail.
    Large polygons with very few boundary vertices are likely under-refined
    (major-road shells) and should not be zoned as neighborhood blocks yet.
    """
    n = len(poly)
    if n < 3:
        return False

    area = _polygon_area(poly)
    if area <= 1.0:
        return False

    # Tiny faces are always valid blocks.
    if area <= 2000.0:
        return True

    # Boundary-complexity score: higher means more local street granularity.
    score = n / max(1.0, math.sqrt(area))

    # Reject very large coarse polygons.
    if area > CHUNK_SIZE * CHUNK_SIZE * 0.035 and score < 0.11:
        return False
    if area > CHUNK_SIZE * CHUNK_SIZE * 0.070 and score < 0.14:
        return False

    return True


def _polygon_area(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))