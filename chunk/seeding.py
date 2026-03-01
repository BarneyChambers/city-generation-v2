"""Deterministic seeding utilities for chunk-based generation."""
from __future__ import annotations

import random

_MASK = 0xFFFFFFFFFFFFFFFF


def stable_mix(*parts: int) -> int:
    """64-bit deterministic hash combining multiple integer parts.

    Ported from graph-gen. Given the same inputs, always produces the same
    output regardless of platform or call order of other RNGs.
    """
    acc = 0x9E3779B97F4A7C15
    for idx, part in enumerate(parts):
        value = int(part) & _MASK
        value ^= (value >> 30) & _MASK
        value = (value * 0xBF58476D1CE4E5B9) & _MASK
        value ^= (value >> 27) & _MASK
        value = (value * 0x94D049BB133111EB) & _MASK
        value ^= (value >> 31) & _MASK
        acc ^= (value + 0x9E3779B97F4A7C15
                + ((idx + 1) << 6) + ((idx + 1) >> 2)) & _MASK
        acc = (acc * 0x9E3779B185EBCA87 + 0x632BE59BD9B4E019) & _MASK
    return acc


def chunk_rng(global_seed: int, salt: int, cx: int, cy: int) -> random.Random:
    """Create a deterministic stdlib Random for a specific chunk + purpose."""
    return random.Random(stable_mix(global_seed, salt, cx, cy))
