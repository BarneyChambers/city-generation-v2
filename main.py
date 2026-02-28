"""City street network generator — entry point.

Usage:
    python main.py              # interactive viewer (drag to pan, scroll to zoom)
    python main.py --ring       # ring-road (ellipse) starting shape
    python main.py --seed 123   # custom RNG seed
    python main.py --png out.png  # save static PNG instead of interactive viewer
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from config import CityConfig
from generation.recursive import generate_city


def _make_ring_road(radius: float = 400.0, n_points: int = 32,
                    squish: float = 0.7) -> np.ndarray:
    """Create an elliptical ring road."""
    angles = np.linspace(0, 2 * math.pi, n_points, endpoint=False)
    xs = radius * np.cos(angles)
    ys = radius * squish * np.sin(angles)
    return np.column_stack([xs, ys])


def main() -> None:
    parser = argparse.ArgumentParser(description="City street generator")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ring", action="store_true",
                        help="Start with a ring road instead of seed points")
    parser.add_argument("--png", type=str, default=None, metavar="PATH",
                        help="Save a static PNG instead of opening the viewer")
    args = parser.parse_args()

    cfg = CityConfig(seed=args.seed)
    ring_road = _make_ring_road() if args.ring else None

    print(f"Generating city (seed={cfg.seed}, levels={len(cfg.levels)}, "
          f"mode={'ring' if args.ring else 'seeds'})...")

    graph = generate_city(cfg, ring_road=ring_road)

    print(f"\nDone! {len(graph.nodes)} nodes, {len(graph.edges)} edges")

    if args.png:
        from visualization.renderer import draw_graph
        draw_graph(graph, title=f"City (seed={cfg.seed})",
                   show=False, save_path=args.png)
        print(f"Saved to {args.png}")
    else:
        from visualization.viewer import CityViewer
        viewer = CityViewer(graph, title=f"City (seed={cfg.seed})")
        viewer.run()


if __name__ == "__main__":
    main()
