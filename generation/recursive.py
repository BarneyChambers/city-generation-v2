from __future__ import annotations

import numpy as np

from config import CityConfig
from graph.planar_graph import PlanarGraph
from graph.face import find_faces, Face
from generation.node_generation import (
    generate_nodes_around_seeds,
    generate_nodes_in_boundary,
)
from generation.edge_creation import connect_edges
from generation.edge_splitting import split_edges


def generate_city(
    config: CityConfig,
    seeds: list[tuple[np.ndarray, float]] | None = None,
    ring_road: np.ndarray | None = None,
) -> PlanarGraph:
    """Generate a full city street network.

    Provide *either* a list of seed points (position, split_number) for
    expansion-based generation, *or* a ring_road polygon (Nx2) to build
    inside a boundary.

    If neither is given, a default 5-seed layout is used.
    """
    rng = np.random.default_rng(config.seed)
    graph = PlanarGraph()

    # --- Level 0 ---------------------------------------------------------
    level_cfg = config.levels[0]

    if ring_road is not None:
        _build_ring_road(graph, ring_road, level=0)
        initial_nodes = list(graph.nodes)
        fill_nodes = generate_nodes_in_boundary(
            graph, ring_road, level_cfg, rng,
        )
        all_level0 = initial_nodes + fill_nodes
    else:
        if seeds is None:
            seeds = _default_seeds()
        all_level0 = generate_nodes_around_seeds(graph, seeds, level_cfg, rng)

    connect_edges(graph, all_level0, level_cfg, config, level=0, rng=rng)
    removed = graph.remove_isolated_nodes()
    print(f"[Level 0] {len(graph.nodes)} nodes, {len(graph.edges)} edges "
          f"({removed} isolated removed)")

    # --- Levels 1 .. N ---------------------------------------------------
    for lvl in range(1, len(config.levels)):
        prev_cfg = config.levels[lvl - 1]
        cur_cfg = config.levels[lvl]

        new_mid = split_edges(graph, prev_cfg.split_distance, level=lvl - 1)
        print(f"[Level {lvl}] Split edges -> {len(new_mid)} new mid-nodes")

        faces = find_faces(graph)
        inner_faces = [f for f in faces if not f.is_outer]
        outer_faces = [f for f in faces if f.is_outer]
        print(f"[Level {lvl}] Found {len(faces)} faces "
              f"({len(inner_faces)} inner, {len(outer_faces)} outer)")

        new_nodes: list = []

        for face in inner_faces:
            poly = face.polygon
            if face.area < cur_cfg.clearance ** 2:
                continue  # too small to fill
            filled = generate_nodes_in_boundary(graph, poly, cur_cfg, rng)
            new_nodes.extend(filled)

        # Outer face: use seed-based expansion from boundary nodes
        for face in outer_faces:
            boundary_nodes = face.nodes
            outer_seeds = [
                (n.position, 0.4) for n in boundary_nodes[::max(1, len(boundary_nodes) // 8)]
            ]
            expanded = generate_nodes_around_seeds(graph, outer_seeds, cur_cfg, rng)
            new_nodes.extend(expanded)

        if new_nodes:
            connect_edges(graph, new_nodes, cur_cfg, config, level=lvl, rng=rng)

        removed = graph.remove_isolated_nodes()
        print(f"[Level {lvl}] {len(graph.nodes)} nodes, {len(graph.edges)} edges "
              f"({removed} isolated removed)")

    return graph


def _build_ring_road(graph: PlanarGraph, polygon: np.ndarray,
                     level: int) -> None:
    """Add the ring road polygon as nodes+edges to the graph."""
    nodes = [graph.add_node(polygon[i]) for i in range(len(polygon))]
    for i in range(len(nodes)):
        graph.add_edge(nodes[i], nodes[(i + 1) % len(nodes)], level=level)
    graph.rebuild_spatial_index()


def _default_seeds() -> list[tuple[np.ndarray, float]]:
    """Central node + 4 cardinal points, split_number 3.5."""
    return [
        (np.array([0.0, 0.0]), 3.5),
        (np.array([300.0, 0.0]), 3.5),
        (np.array([-300.0, 0.0]), 3.5),
        (np.array([0.0, 300.0]), 3.5),
        (np.array([0.0, -300.0]), 3.5),
    ]
