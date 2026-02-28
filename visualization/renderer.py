from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from graph.planar_graph import PlanarGraph


_EDGE_WIDTHS = {0: 2.0, 1: 1.2, 2: 0.6}
_NODE_SIZES = {0: 8, 1: 4, 2: 2}


def draw_graph(graph: PlanarGraph, title: str = "City",
               show: bool = True, save_path: str | None = None,
               face_polygons: list[np.ndarray] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_facecolor("white")

    if face_polygons:
        rng = np.random.default_rng(0)
        for poly in face_polygons:
            color = rng.random(3) * 0.5 + 0.5
            ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=0.3)

    max_level = max((e.level for e in graph.edges), default=0)

    for level in range(max_level + 1):
        edges_at_level = [e for e in graph.edges if e.level == level]
        if not edges_at_level:
            continue
        segments = [
            [e.node_a.position, e.node_b.position] for e in edges_at_level
        ]
        lw = _EDGE_WIDTHS.get(level, 0.4)
        lc = LineCollection(segments, linewidths=lw, colors="black", zorder=1)
        ax.add_collection(lc)

    for level in range(max_level + 1):
        nodes_at_level = _nodes_at_level(graph, level, max_level)
        if not nodes_at_level:
            continue
        positions = np.array([n.position for n in nodes_at_level])
        s = _NODE_SIZES.get(level, 1)
        ax.scatter(positions[:, 0], positions[:, 1], s=s,
                   c="black", zorder=2)

    # Also draw isolated nodes (degree 0) that might exist during debugging
    isolated = [n for n in graph.nodes if n.degree == 0]
    if isolated:
        positions = np.array([n.position for n in isolated])
        ax.scatter(positions[:, 0], positions[:, 1], s=6,
                   c="red", zorder=3, marker="x")

    ax.autoscale_view()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def _nodes_at_level(graph: PlanarGraph, level: int, max_level: int) -> list:
    """Heuristic: a node 'belongs' to the lowest level of its edges."""
    result = []
    for n in graph.nodes:
        if not n.edges:
            continue
        min_lvl = min(e.level for e in n.edges)
        if min_lvl == level:
            result.append(n)
    return result
