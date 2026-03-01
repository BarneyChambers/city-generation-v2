"""Chunk-based city renderer using Pygame.

Draws edges from the chunk cache with zoom-adaptive line widths
that maintain visual hierarchy at all zoom levels.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import pygame

from chunk.classification import effective_chunk_density
from chunk.chunk_types import ChunkData, CHUNK_SIZE
from chunk.runtime import world_to_screen
from zoning.zone_types import ZoneType, ZONE_COLORS

_EDGE_COLORS = {
    0: (30, 30, 30),
    1: (70, 70, 70),
    2: (130, 130, 130),
}

_BASE_WIDTHS = {0: 3.0, 1: 1.6, 2: 0.8}
_MIN_WIDTHS = {0: 2, 1: 1, 2: 1}
_MAX_WIDTHS = {0: 8, 1: 4, 2: 2}


def draw_chunks(
    screen: pygame.Surface,
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    visible_chunks: List[Tuple[int, int]],
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> None:
    w = screen.get_width()
    h = screen.get_height()

    for coord in visible_chunks:
        data = chunk_cache.get(coord)
        if data is None:
            continue
        positions, edges, *_ = data
        _draw_chunk_edges(screen, positions, edges, zoom, offset_x, offset_y, w, h)


def _draw_chunk_edges(
    screen: pygame.Surface,
    positions: List[Tuple[float, float]],
    edges: List[Tuple[int, int, int]],
    zoom: float,
    offset_x: float,
    offset_y: float,
    w: int,
    h: int,
) -> None:
    zoom_factor = max(0.4, min(zoom * 1.8, 4.0))

    for a_idx, b_idx, level in edges:
        ax, ay = positions[a_idx]
        bx, by = positions[b_idx]

        sx1, sy1 = world_to_screen(ax, ay, zoom, offset_x, offset_y)
        sx2, sy2 = world_to_screen(bx, by, zoom, offset_x, offset_y)

        if (sx1 < -50 and sx2 < -50) or (sx1 > w + 50 and sx2 > w + 50):
            continue
        if (sy1 < -50 and sy2 < -50) or (sy1 > h + 50 and sy2 > h + 50):
            continue

        color = _EDGE_COLORS.get(level, (170, 170, 170))
        base_w = _BASE_WIDTHS.get(level, 0.5)
        lo = _MIN_WIDTHS.get(level, 1)
        hi = _MAX_WIDTHS.get(level, 4)
        lw = max(lo, min(hi, round(base_w * zoom_factor)))

        pygame.draw.line(
            screen, color,
            (int(sx1), int(sy1)),
            (int(sx2), int(sy2)),
            lw,
        )


def draw_zones(
    screen: pygame.Surface,
    chunk_cache: Dict[Tuple[int, int], ChunkData],
    visible_chunks: List[Tuple[int, int]],
    zoom: float,
    offset_x: float,
    offset_y: float,
) -> None:
    sw = screen.get_width()
    sh = screen.get_height()
    overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)

    for coord in visible_chunks:
        data = chunk_cache.get(coord)
        if data is None or len(data) < 3:
            continue
        zones = data[2]
        if not zones:
            continue

        for zone_type_int, poly_pts in zones:
            if len(poly_pts) < 3:
                continue
            screen_pts = []
            min_sx = sw + 1
            max_sx = -1
            min_sy = sh + 1
            max_sy = -1
            for wx, wy in poly_pts:
                sx, sy = world_to_screen(wx, wy, zoom, offset_x, offset_y)
                screen_pts.append((int(sx), int(sy)))
                min_sx = min(min_sx, sx)
                max_sx = max(max_sx, sx)
                min_sy = min(min_sy, sy)
                max_sy = max(max_sy, sy)

            if max_sx < 0 or min_sx > sw or max_sy < 0 or min_sy > sh:
                continue

            zt = ZoneType(zone_type_int)
            color = ZONE_COLORS.get(zt, (180, 180, 180, 60))
            pygame.draw.polygon(overlay, color, screen_pts)

    screen.blit(overlay, (0, 0))


_BORDER_COLOR = (80, 160, 240)
_RURAL_FILL = (110, 150, 220, 45)
_RURAL_HATCH = (90, 130, 210, 90)


def draw_chunk_borders(
    screen: pygame.Surface,
    visible_chunks: List[Tuple[int, int]],
    zoom: float,
    offset_x: float,
    offset_y: float,
    global_seed: int,
    city_probability: float,
    noise_scale: float,
    inner_city_density_floor: float,
) -> None:
    sw = screen.get_width()
    sh = screen.get_height()
    overlay = pygame.Surface((sw, sh), pygame.SRCALPHA)

    for cx, cy in visible_chunks:
        wx = cx * CHUNK_SIZE
        wy = cy * CHUNK_SIZE

        x0, y0 = world_to_screen(wx, wy, zoom, offset_x, offset_y)
        x1, y1 = world_to_screen(wx + CHUNK_SIZE, wy + CHUNK_SIZE,
                                  zoom, offset_x, offset_y)

        left = min(x0, x1)
        top = min(y0, y1)
        right = max(x0, x1)
        bot = max(y0, y1)

        if right < 0 or left > sw or bot < 0 or top > sh:
            continue

        rect = pygame.Rect(
            int(left),
            int(top),
            int(right - left),
            int(bot - top),
        )
        if rect.width <= 1 or rect.height <= 1:
            continue

        density = effective_chunk_density(
            global_seed,
            cx,
            cy,
            city_probability,
            noise_scale,
            inner_city_density_floor,
        )
        if density <= 0.0:
            pygame.draw.rect(overlay, _RURAL_FILL, rect, 0)
            step = max(14, int(min(rect.width, rect.height) * 0.14))
            for x in range(rect.left - rect.height, rect.right, step):
                start = (x, rect.bottom)
                end = (x + rect.height, rect.top)
                pygame.draw.line(overlay, _RURAL_HATCH, start, end, 1)

        pygame.draw.rect(screen, _BORDER_COLOR, rect, 1)
    screen.blit(overlay, (0, 0))