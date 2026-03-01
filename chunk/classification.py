"""Chunk city/rural classification with neighborhood-aware smoothing."""
from __future__ import annotations

from chunk.noise import sample_density

_RAW_DENSITY_CACHE: dict[tuple[int, int, int, float, float], float] = {}
_NEIGHBOR_STATS_CACHE: dict[tuple[int, int, int, float, float], tuple[int, bool]] = {}
_EFFECTIVE_DENSITY_CACHE: dict[tuple[int, int, int, float, float, float], float] = {}

_CORE_NEIGHBOR_MIN = 6
_BOUNDARY_SCALE_BASE = 0.75
_BOUNDARY_SCALE_RANGE = 0.50


def _raw_density(
    global_seed: int,
    cx: int,
    cy: int,
    city_probability: float,
    noise_scale: float,
) -> float:
    threshold = 1.0 - city_probability
    key = (global_seed, cx, cy, float(city_probability), float(noise_scale))
    cached = _RAW_DENSITY_CACHE.get(key)
    if cached is not None:
        return cached

    raw = sample_density(global_seed, cx, cy, noise_scale)
    if raw <= threshold:
        density = 0.0
    else:
        density = min(1.0, (raw - threshold) / max(0.01, 1.0 - threshold))
    _RAW_DENSITY_CACHE[key] = density
    return density


def _neighbor_stats(
    global_seed: int,
    cx: int,
    cy: int,
    city_probability: float,
    noise_scale: float,
) -> tuple[int, bool]:
    """Return (raw_city_neighbor_count, all_cardinals_are_raw_city)."""
    key = (global_seed, cx, cy, float(city_probability), float(noise_scale))
    cached = _NEIGHBOR_STATS_CACHE.get(key)
    if cached is not None:
        return cached

    neighbors_city = 0
    cardinals_city = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            density = _raw_density(
                global_seed,
                cx + dx,
                cy + dy,
                city_probability,
                noise_scale,
            )
            if density > 0.0:
                neighbors_city += 1
                if abs(dx) + abs(dy) == 1:
                    cardinals_city += 1

    result = (neighbors_city, cardinals_city == 4)
    _NEIGHBOR_STATS_CACHE[key] = result
    return result


def effective_chunk_density(
    global_seed: int,
    cx: int,
    cy: int,
    city_probability: float,
    noise_scale: float,
    inner_city_density_floor: float,
) -> float:
    """City density in [0,1] with neighborhood-aware hole suppression."""
    key = (
        global_seed,
        cx,
        cy,
        float(city_probability),
        float(noise_scale),
        float(inner_city_density_floor),
    )
    cached = _EFFECTIVE_DENSITY_CACHE.get(key)
    if cached is not None:
        return cached

    raw = _raw_density(global_seed, cx, cy, city_probability, noise_scale)
    neighbors_city, cardinals_all_city = _neighbor_stats(
        global_seed, cx, cy, city_probability, noise_scale,
    )
    neighbor_ratio = neighbors_city / 8.0
    core_city = cardinals_all_city or neighbors_city >= _CORE_NEIGHBOR_MIN

    if core_city:
        # Interior-city chunks are promoted to avoid sparse "holes".
        floor = max(0.0, min(1.0, inner_city_density_floor))
        density = max(raw, floor)
    elif raw > 0.0:
        # Boundary-city chunks remain city but taper toward rural edges.
        density = raw * (_BOUNDARY_SCALE_BASE + _BOUNDARY_SCALE_RANGE * neighbor_ratio)
        density = min(1.0, density)
    else:
        density = 0.0

    _EFFECTIVE_DENSITY_CACHE[key] = density
    return density


def is_city_chunk(
    global_seed: int,
    cx: int,
    cy: int,
    city_probability: float,
    noise_scale: float,
    inner_city_density_floor: float,
) -> bool:
    return effective_chunk_density(
        global_seed, cx, cy, city_probability, noise_scale, inner_city_density_floor,
    ) > 0.0
