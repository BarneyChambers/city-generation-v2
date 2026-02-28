"""Interactive city viewer using Pygame — drag to pan, scroll to zoom."""
from __future__ import annotations

import pygame

from graph.planar_graph import PlanarGraph

WIDTH = 1200
HEIGHT = 900
BG_COLOR = (255, 255, 255)
MIN_ZOOM = 0.05
MAX_ZOOM = 10.0
ZOOM_IN = 1.12
ZOOM_OUT = 1.0 / ZOOM_IN

_EDGE_WIDTHS = {0: 2.5, 1: 1.4, 2: 0.7}
_EDGE_COLORS = {
    0: (34, 34, 34),
    1: (85, 85, 85),
    2: (136, 136, 136),
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _world_to_screen(wx: float, wy: float,
                     zoom: float, ox: float, oy: float) -> tuple[float, float]:
    return wx * zoom + ox, -wy * zoom + oy


def _screen_to_world(sx: float, sy: float,
                     zoom: float, ox: float, oy: float) -> tuple[float, float]:
    if zoom == 0.0:
        return 0.0, 0.0
    return (sx - ox) / zoom, -(sy - oy) / zoom


class CityViewer:
    def __init__(self, graph: PlanarGraph, title: str = "City") -> None:
        self.graph = graph
        self.title = title

        # Pre-extract edge data so we aren't chasing object refs every frame.
        self.edge_data: list[list[tuple[float, float, float, float, int]]] = []
        max_level = max((e.level for e in graph.edges), default=0)
        for lvl in range(max_level + 1):
            self.edge_data.append([
                (
                    float(e.node_a.position[0]),
                    float(e.node_a.position[1]),
                    float(e.node_b.position[0]),
                    float(e.node_b.position[1]),
                    e.level,
                )
                for e in graph.edges if e.level == lvl
            ])

        # Compute bounding box to set initial view.
        xs = [n.position[0] for n in graph.nodes]
        ys = [n.position[1] for n in graph.nodes]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        world_w = max_x - min_x or 1.0
        world_h = max_y - min_y or 1.0
        cx = (min_x + max_x) / 2
        cy = (min_y + max_y) / 2

        self.zoom = min(WIDTH / world_w, HEIGHT / world_h) * 0.9
        self.offset_x = WIDTH / 2 - cx * self.zoom
        self.offset_y = HEIGHT / 2 + cy * self.zoom  # y-flip

    def run(self) -> None:
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(self.title)
        screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
        clock = pygame.time.Clock()

        is_panning = False
        last_mouse = (0, 0)

        running = True
        needs_redraw = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (event.w, event.h), pygame.RESIZABLE)
                    needs_redraw = True

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    is_panning = True
                    last_mouse = event.pos

                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    is_panning = False

                elif event.type == pygame.MOUSEMOTION:
                    if is_panning:
                        dx = event.pos[0] - last_mouse[0]
                        dy = event.pos[1] - last_mouse[1]
                        self.offset_x += dx
                        self.offset_y += dy
                        last_mouse = event.pos
                        needs_redraw = True

                elif event.type == pygame.MOUSEWHEEL:
                    mx, my = pygame.mouse.get_pos()
                    wx, wy = _screen_to_world(
                        mx, my, self.zoom, self.offset_x, self.offset_y)
                    if event.y > 0:
                        self.zoom = _clamp(self.zoom * ZOOM_IN, MIN_ZOOM, MAX_ZOOM)
                    else:
                        self.zoom = _clamp(self.zoom * ZOOM_OUT, MIN_ZOOM, MAX_ZOOM)
                    self.offset_x = mx - wx * self.zoom
                    self.offset_y = my + wy * self.zoom
                    needs_redraw = True

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            if needs_redraw:
                self._draw(screen)
                pygame.display.flip()
                needs_redraw = False

            clock.tick(60)

        pygame.quit()

    def _draw(self, screen: pygame.Surface) -> None:
        screen.fill(BG_COLOR)
        w = screen.get_width()
        h = screen.get_height()

        for level_edges in self.edge_data:
            if not level_edges:
                continue
            lvl = level_edges[0][4]
            color = _EDGE_COLORS.get(lvl, (170, 170, 170))
            base_w = _EDGE_WIDTHS.get(lvl, 0.4)
            lw = max(1, int(base_w * min(self.zoom / 1.0, 3.0)))

            for x1, y1, x2, y2, _ in level_edges:
                sx1, sy1 = _world_to_screen(
                    x1, y1, self.zoom, self.offset_x, self.offset_y)
                sx2, sy2 = _world_to_screen(
                    x2, y2, self.zoom, self.offset_x, self.offset_y)

                # Rough clip: skip edges fully outside the window.
                if (sx1 < -50 and sx2 < -50) or (sx1 > w + 50 and sx2 > w + 50):
                    continue
                if (sy1 < -50 and sy2 < -50) or (sy1 > h + 50 and sy2 > h + 50):
                    continue

                pygame.draw.line(screen, color,
                                 (int(sx1), int(sy1)),
                                 (int(sx2), int(sy2)), lw)
