"""Deterministic 2D noise sampling for city density.

Uses opensimplex to produce spatially coherent density values so nearby
chunks tend to share the same city/rural classification, forming clusters.
"""
from __future__ import annotations

from opensimplex import OpenSimplex

from chunk.chunk_types import CHUNK_SIZE

_cache: dict[int, OpenSimplex] = {}


def _get_noise(seed: int) -> OpenSimplex:
    if seed not in _cache:
        _cache[seed] = OpenSimplex(seed)
    return _cache[seed]


def sample_density(global_seed: int, cx: int, cy: int, scale: float) -> float:
    """Return a density value in [0, 1] for the chunk at (cx, cy).

    *scale* is in chunk units: scale=4 means noise features span ~4 chunks.
    """
    gen = _get_noise(global_seed)
    nx = (cx + 0.5) / max(scale, 0.1)
    ny = (cy + 0.5) / max(scale, 0.1)
    raw = gen.noise2(nx, ny)
    return (raw + 1.0) * 0.5