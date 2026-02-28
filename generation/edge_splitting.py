from __future__ import annotations

import math

import numpy as np

from graph.node import Node
from graph.edge import Edge
from graph.planar_graph import PlanarGraph


def split_edges(graph: PlanarGraph, split_distance: float, level: int) -> list[Node]:
    """Subdivide all edges at *level* into segments of ~*split_distance*.

    Returns the list of newly created mid-nodes.
    """
    if split_distance <= 0:
        return []

    edges_to_split = [e for e in graph.edges if e.level == level]
    new_nodes: list[Node] = []

    for edge in edges_to_split:
        length = edge.length
        if length < split_distance * 1.5:
            continue  # too short to bother splitting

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

    graph.rebuild_spatial_index()
    return new_nodes
