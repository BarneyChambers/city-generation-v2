"""Viewport chunk management — visibility and pruning."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from config import VISIBLE_PAD, MAX_CHUNK_RADIUS
from chunk.chunk_types import CHUNK_SIZE, ChunkData


def screen_to_world(sx: float, sy: float,
                    zoom: float, ox: float, oy: float) -> Tuple[float, float]:
    if zoom == 0.0:
        return 0.0, 0.0
    return (sx - ox) / zoom, -(sy - oy) / zoom


def world_to_screen(wx: float, wy: float,
                    zoom: float, ox: float, oy: float) -> Tuple[float, float]:
    return wx * zoom + ox, -wy * zoom + oy


def get_visible_chunks(
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> List[Tuple[int, int]]:
    """Return chunk coordinates that overlap the current viewport."""
    tl_wx, tl_wy = screen_to_world(0, 0, zoom, offset_x, offset_y)
    br_wx, br_wy = screen_to_world(width, height, zoom, offset_x, offset_y)

    min_x = min(tl_wx, br_wx)
    max_x = max(tl_wx, br_wx)
    min_y = min(tl_wy, br_wy)
    max_y = max(tl_wy, br_wy)

    min_cx = math.floor(min_x / CHUNK_SIZE) - VISIBLE_PAD
    max_cx = math.floor(max_x / CHUNK_SIZE) + VISIBLE_PAD
    min_cy = math.floor(min_y / CHUNK_SIZE) - VISIBLE_PAD
    max_cy = math.floor(max_y / CHUNK_SIZE) + VISIBLE_PAD

    return [(cx, cy)
            for cx in range(min_cx, max_cx + 1)
            for cy in range(min_cy, max_cy + 1)]


def viewport_center_chunk(
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> Tuple[int, int]:
    wx, wy = screen_to_world(width / 2, height / 2, zoom, offset_x, offset_y)
    return math.floor(wx / CHUNK_SIZE), math.floor(wy / CHUNK_SIZE)


def prune_far_chunks(
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    width: int,
    height: int,
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> int:
    """Remove chunks beyond MAX_CHUNK_RADIUS from the viewport center.
    Returns the count of pruned chunks."""
    if not chunk_cache:
        return 0
    ccx, ccy = viewport_center_chunk(width, height, zoom, offset_x, offset_y)
    to_delete = [
        key for key in chunk_cache
        if max(abs(key[0] - ccx), abs(key[1] - ccy)) > MAX_CHUNK_RADIUS
    ]
    for key in to_delete:
        del chunk_cache[key]
    return len(to_delete)
