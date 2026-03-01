"""Infinite city viewer -- Pygame app with chunk-based on-demand generation."""
from __future__ import annotations

import argparse
from typing import Dict, Tuple

import pygame

from config import (
    CityConfig, LevelConfig, WIDTH, HEIGHT, FPS, BG_COLOR,
    MIN_ZOOM, MAX_ZOOM, PANEL_WIDTH,
    SUBMIT_BUDGET_IDLE, SUBMIT_BUDGET_PANNING,
    CONSUME_BUDGET_IDLE, CONSUME_BUDGET_MOVING,
    POST_MOTION_BURST_FRAMES, POST_MOTION_BUDGET,
)
from chunk.chunk_types import ChunkData
from chunk.workers import ChunkWorkerPool
from chunk.classification import effective_chunk_density
from chunk.runtime import (
    get_visible_chunks, viewport_center_chunk, prune_far_chunks,
    screen_to_world,
)
from visualization.viewer import draw_chunks, draw_chunk_borders, draw_zones
from visualization.panel import Panel

ZOOM_IN = 1.12
ZOOM_OUT = 1.0 / ZOOM_IN


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _apply_panel_to_config(panel: Panel, config: CityConfig) -> None:
    """Push slider values into config."""
    config.city_probability = panel.slider_city_prob.value
    config.inner_city_density_floor = panel.slider_inner_city_density.value
    config.city_inset = panel.slider_city_inset.value
    config.noise_scale = panel.slider_noise_scale.value
    config.seed = int(panel.slider_seed.value)

    new_l0_clear = panel.slider_l0_clearance.value
    old = config.levels[0]
    if abs(old.clearance - new_l0_clear) > 0.5:
        ratio = new_l0_clear / 80.0
        config.levels[0] = LevelConfig(
            clearance=new_l0_clear,
            extension_range=(90.0 * ratio, 150.0 * ratio),
            connection_radius=160.0 * ratio,
            split_distance=new_l0_clear,
            num_candidates=old.num_candidates,
        )


def _ordered_missing_chunks(
    missing: list[tuple[int, int]],
    ccx: int,
    ccy: int,
    global_seed: int,
    config: CityConfig,
) -> list[tuple[int, int]]:
    """Interleave likely heavy/light chunks while staying center-prioritized."""
    if not missing:
        return []

    by_dist: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]]]] = {}

    for coord in missing:
        cx, cy = coord
        dist = abs(cx - ccx) + abs(cy - ccy)
        city_group, rural_group = by_dist.setdefault(dist, ([], []))
        density = effective_chunk_density(
            global_seed,
            cx,
            cy,
            config.city_probability,
            config.noise_scale,
            config.inner_city_density_floor,
        )
        if density > 0.0:
            city_group.append(coord)
        else:
            rural_group.append(coord)

    ordered: list[tuple[int, int]] = []
    for dist in sorted(by_dist.keys()):
        city_group, rural_group = by_dist[dist]
        i = 0
        while i < len(city_group) or i < len(rural_group):
            if i < len(rural_group):
                ordered.append(rural_group[i])
            if i < len(city_group):
                ordered.append(city_group[i])
            i += 1
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Infinite city generator")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = CityConfig(seed=args.seed)
    global_seed = config.seed

    pygame.display.init()
    pygame.font.init()
    pygame.display.set_caption(f"City Generator (seed={global_seed})")
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 13)

    panel = Panel(WIDTH, HEIGHT, PANEL_WIDTH)
    panel.slider_seed.value = float(global_seed)
    panel.slider_city_prob.value = config.city_probability
    panel.slider_inner_city_density.value = config.inner_city_density_floor
    panel.slider_noise_scale.value = config.noise_scale
    panel.slider_city_inset.value = config.city_inset
    panel.slider_l0_clearance.value = config.levels[0].clearance

    chunk_cache: Dict[Tuple[int, int], ChunkData] = {}
    worker_pool = ChunkWorkerPool()
    world_version = 1

    zoom = 0.5
    offset_x = float(WIDTH) / 2
    offset_y = float(HEIGHT) / 2

    is_panning = False
    last_mouse = (0, 0)
    post_motion_burst = 0

    running = True
    while running:
        moving = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue

            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
                continue

            if event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(
                    (event.w, event.h), pygame.RESIZABLE)
                panel.reposition(event.w, event.h)
                continue

            if panel.contains(pygame.mouse.get_pos()):
                panel.handle_event(event)
                if event.type == pygame.MOUSEBUTTONUP:
                    is_panning = False
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                is_panning = True
                last_mouse = event.pos

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                is_panning = False

            elif event.type == pygame.MOUSEMOTION:
                if is_panning:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    offset_x += dx
                    offset_y += dy
                    last_mouse = event.pos
                    moving = True

            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                wx, wy = screen_to_world(mx, my, zoom, offset_x, offset_y)
                if event.y > 0:
                    zoom = _clamp(zoom * ZOOM_IN, MIN_ZOOM, MAX_ZOOM)
                else:
                    zoom = _clamp(zoom * ZOOM_OUT, MIN_ZOOM, MAX_ZOOM)
                offset_x = mx - wx * zoom
                offset_y = my + wy * zoom
                moving = True

        if panel.any_changed():
            _apply_panel_to_config(panel, config)
            global_seed = config.seed
            chunk_cache.clear()
            worker_pool.clear_tracking()
            world_version += 1
            pygame.display.set_caption(f"City Generator (seed={global_seed})")

        if moving or is_panning:
            submit_budget = SUBMIT_BUDGET_PANNING
            consume_budget = CONSUME_BUDGET_MOVING
        else:
            submit_budget = SUBMIT_BUDGET_IDLE
            consume_budget = CONSUME_BUDGET_IDLE

        if not moving and post_motion_burst > 0:
            submit_budget = max(submit_budget, POST_MOTION_BUDGET)
            consume_budget = max(consume_budget, POST_MOTION_BUDGET)
            post_motion_burst -= 1
        elif moving:
            post_motion_burst = POST_MOTION_BURST_FRAMES

        completed = worker_pool.poll_completed(consume_budget)
        for version, cx, cy, data, elapsed_ms in completed:
            if version == world_version:
                chunk_cache[(cx, cy)] = data

        w = screen.get_width()
        h = screen.get_height()
        map_w = w - PANEL_WIDTH
        visible = get_visible_chunks(map_w, h, zoom, offset_x, offset_y)
        ccx, ccy = viewport_center_chunk(map_w, h, zoom, offset_x, offset_y)

        missing = [c for c in visible if c not in chunk_cache]
        missing = _ordered_missing_chunks(missing, ccx, ccy, global_seed, config)
        submitted = 0
        for coord in missing:
            if submitted >= submit_budget:
                break
            if worker_pool.has_in_flight(world_version, coord):
                continue
            if worker_pool.submit(world_version, global_seed, config, coord):
                submitted += 1

        prune_far_chunks(chunk_cache, map_w, h, zoom, offset_x, offset_y)

        screen.fill(BG_COLOR)

        clip_rect = pygame.Rect(0, 0, map_w, h)
        screen.set_clip(clip_rect)
        if panel.toggle_show_zones.value:
            draw_zones(screen, chunk_cache, visible, zoom, offset_x, offset_y)
        draw_chunks(screen, chunk_cache, visible, zoom, offset_x, offset_y)
        if panel.toggle_chunk_borders.value:
            draw_chunk_borders(
                screen,
                visible,
                zoom,
                offset_x,
                offset_y,
                global_seed,
                config.city_probability,
                config.noise_scale,
                config.inner_city_density_floor,
            )
        screen.set_clip(None)

        panel.draw(screen, font)

        n_cached = len(chunk_cache)
        n_visible = len(visible)
        n_flight = worker_pool.in_flight_count()
        hud = f"chunks: {n_cached} cached  {n_visible} vis  {n_flight} gen"
        text_surf = font.render(hud, True, (80, 80, 80))
        screen.blit(text_surf, (8, 8))

        pygame.display.flip()
        clock.tick(FPS)

    worker_pool.close()
    pygame.quit()


if __name__ == "__main__":
    main()