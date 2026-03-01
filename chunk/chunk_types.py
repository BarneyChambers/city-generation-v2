"""Chunk data types and coordinate helpers."""
from __future__ import annotations

import math
from typing import Tuple, List

CHUNK_SIZE = 1200

# (node_positions, edges)
#   node_positions: list of (x, y) in world coords
#   edges: list of (node_a_idx, node_b_idx, level)
ChunkData = Tuple[
    List[Tuple[float, float]],
    List[Tuple[int, int, int]],
]


def chunk_coords_for_world(x: float, y: float) -> Tuple[int, int]:
    return math.floor(x / CHUNK_SIZE), math.floor(y / CHUNK_SIZE)


def chunk_world_origin(cx: int, cy: int) -> Tuple[float, float]:
    """Return the (x0, y0) bottom-left corner of chunk (cx, cy) in world coords."""
    return cx * CHUNK_SIZE, cy * CHUNK_SIZE
