"""Parameter slider panel for real-time tuning of city generation."""
from __future__ import annotations

from typing import List, Tuple, Optional

import pygame

from zoning.zone_types import ZoneType, ZONE_NAMES, ZONE_COLORS


class Slider:
    """Horizontal slider with label and value display."""

    def __init__(
        self, x: int, y: int, w: int,
        label: str, min_val: float, max_val: float, value: float,
        fmt: str = ".2f",
    ) -> None:
        self.x = x
        self.y = y
        self.w = w
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.value = value
        self.fmt = fmt
        self.dragging = False
        self.track_rect = pygame.Rect(x, y + 18, w, 12)
        self._old_value = value

    @property
    def changed(self) -> bool:
        c = abs(self.value - self._old_value) > 1e-9
        self._old_value = self.value
        return c

    def _frac(self) -> float:
        if self.max_val == self.min_val:
            return 0.0
        return (self.value - self.min_val) / (self.max_val - self.min_val)

    def _thumb_x(self) -> int:
        return self.x + int(self._frac() * self.w)

    def _val_from_x(self, mx: int) -> float:
        frac = max(0.0, min(1.0, (mx - self.x) / self.w))
        return self.min_val + frac * (self.max_val - self.min_val)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            expanded = self.track_rect.inflate(10, 16)
            if expanded.collidepoint(event.pos):
                self.dragging = True
                self.value = self._val_from_x(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                return True
        elif event.type == pygame.MOUSEMOTION:
            if self.dragging:
                self.value = self._val_from_x(event.pos[0])
                return True
        return False

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        val_str = f"{self.value:{self.fmt}}"
        label_surf = font.render(f"{self.label}: {val_str}", True, (50, 50, 50))
        screen.blit(label_surf, (self.x, self.y))

        pygame.draw.rect(screen, (200, 200, 200), self.track_rect)
        pygame.draw.rect(screen, (160, 160, 160), self.track_rect, 1)

        tx = self._thumb_x()
        thumb = pygame.Rect(tx - 5, self.track_rect.y - 2, 10, 16)
        color = (80, 130, 200) if self.dragging else (100, 100, 100)
        pygame.draw.rect(screen, color, thumb)
        pygame.draw.rect(screen, (60, 60, 60), thumb, 1)


class Toggle:
    """Clickable on/off toggle with label."""

    def __init__(self, x: int, y: int, label: str, value: bool = False) -> None:
        self.x = x
        self.y = y
        self.label = label
        self.value = value
        self.box_rect = pygame.Rect(x, y + 1, 14, 14)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            hit = self.box_rect.inflate(8, 8)
            if hit.collidepoint(event.pos):
                self.value = not self.value
                return True
        return False

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        pygame.draw.rect(screen, (200, 200, 200), self.box_rect)
        pygame.draw.rect(screen, (120, 120, 120), self.box_rect, 1)
        if self.value:
            inner = self.box_rect.inflate(-4, -4)
            pygame.draw.rect(screen, (80, 130, 200), inner)

        label_surf = font.render(self.label, True, (50, 50, 50))
        screen.blit(label_surf, (self.x + 20, self.y))


class Panel:
    """Side panel with sliders and toggles for real-time parameter tuning."""

    def __init__(self, screen_w: int, screen_h: int, panel_w: int) -> None:
        self.panel_w = panel_w
        self.x = screen_w - panel_w
        self.h = screen_h
        self.bg_color = (245, 245, 245)
        self.border_color = (200, 200, 200)

        pad = 12
        sw = panel_w - 2 * pad
        sx = self.x + pad
        y = 36

        self.slider_city_prob = Slider(
            sx, y, sw, "City prob", 0.0, 1.0, 0.5, fmt=".2f")
        y += 50
        self.slider_noise_scale = Slider(
            sx, y, sw, "Noise scale", 1.0, 10.0, 4.0, fmt=".1f")
        y += 50
        self.slider_city_inset = Slider(
            sx, y, sw, "City inset", 0.04, 0.40, 0.10, fmt=".2f")
        y += 50
        self.slider_inner_city_density = Slider(
            sx, y, sw, "Inner city dens", 0.40, 1.00, 0.85, fmt=".2f")
        y += 50
        self.slider_l0_clearance = Slider(
            sx, y, sw, "L0 clear", 30.0, 150.0, 80.0, fmt=".0f")
        y += 50
        self.slider_seed = Slider(
            sx, y, sw, "Seed", 1, 200, 42, fmt=".0f")
        y += 50

        self.toggle_chunk_borders = Toggle(sx, y, "Chunk borders + rural mask", False)
        y += 30
        self.toggle_show_zones = Toggle(sx, y, "Show zones", False)
        y += 30

        self.sliders: list[Slider] = [
            self.slider_city_prob,
            self.slider_noise_scale,
            self.slider_city_inset,
            self.slider_inner_city_density,
            self.slider_l0_clearance,
            self.slider_seed,
        ]
        self.toggles: list[Toggle] = [
            self.toggle_chunk_borders,
            self.toggle_show_zones,
        ]

    def reposition(self, screen_w: int, screen_h: int) -> None:
        old_x = self.x
        self.x = screen_w - self.panel_w
        self.h = screen_h
        dx = self.x - old_x
        for s in self.sliders:
            s.x += dx
            s.track_rect.x += dx
        for t in self.toggles:
            t.x += dx
            t.box_rect.x += dx

    def contains(self, pos: Tuple[int, int]) -> bool:
        return pos[0] >= self.x

    def handle_event(self, event: pygame.event.Event) -> bool:
        for s in self.sliders:
            if s.handle_event(event):
                return True
        for t in self.toggles:
            if t.handle_event(event):
                return True
        return False

    def any_changed(self) -> bool:
        return any(s.changed for s in self.sliders)

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        panel_rect = pygame.Rect(self.x, 0, self.panel_w, self.h)
        pygame.draw.rect(screen, self.bg_color, panel_rect)
        pygame.draw.line(screen, self.border_color,
                         (self.x, 0), (self.x, self.h), 1)

        title = font.render("Parameters", True, (40, 40, 40))
        screen.blit(title, (self.x + 12, 10))

        for s in self.sliders:
            s.draw(screen, font)
        for t in self.toggles:
            t.draw(screen, font)

        if self.toggle_show_zones.value:
            self._draw_zone_legend(screen, font)

        hint = font.render("Drag sliders to regen", True, (140, 140, 140))
        screen.blit(hint, (self.x + 12, self.h - 24))

    def _draw_zone_legend(
        self, screen: pygame.Surface, font: pygame.font.Font,
    ) -> None:
        pad = 12
        sx = self.x + pad
        y = self.toggle_show_zones.y + 28
        swatch_size = 12
        row_height = 18

        header = font.render("Zone Legend", True, (40, 40, 40))
        screen.blit(header, (sx, y))
        y += row_height + 2

        for zt in ZoneType:
            r, g, b, _a = ZONE_COLORS[zt]
            swatch_rect = pygame.Rect(sx, y + 1, swatch_size, swatch_size)
            pygame.draw.rect(screen, (r, g, b), swatch_rect)
            pygame.draw.rect(screen, (120, 120, 120), swatch_rect, 1)
            label = font.render(ZONE_NAMES[zt], True, (50, 50, 50))
            screen.blit(label, (sx + swatch_size + 6, y))
            y += row_height