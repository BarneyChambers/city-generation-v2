from __future__ import annotations

import os
from dataclasses import dataclass, field

# ---- Chunk geometry ----
CHUNK_SIZE = 1200

# ---- Viewport ----
VISIBLE_PAD = 1
MAX_CHUNK_RADIUS = 5

# ---- Worker pool ----
WORKER_PROCESSES = max(2, (os.cpu_count() or 4) - 1)
MAX_IN_FLIGHT = 96

# ---- Budgets (chunks per frame) ----
SUBMIT_BUDGET_IDLE = 12
SUBMIT_BUDGET_PANNING = 6
CONSUME_BUDGET_IDLE = 20
CONSUME_BUDGET_MOVING = 8
SURFACE_BUDGET_IDLE = 4
SURFACE_BUDGET_PANNING = 2
POST_MOTION_BURST_FRAMES = 18
POST_MOTION_BUDGET = 20

# ---- Display ----
WIDTH = 1200
HEIGHT = 900
FPS = 60
MIN_ZOOM = 0.01
MAX_ZOOM = 6.0
BG_COLOR = (255, 255, 255)
PANEL_WIDTH = 220


@dataclass
class LevelConfig:
    clearance: float
    extension_range: tuple[float, float]
    connection_radius: float
    split_distance: float
    num_candidates: int = 14

    @property
    def extension_min(self) -> float:
        return self.extension_range[0]

    @property
    def extension_max(self) -> float:
        return self.extension_range[1]


@dataclass
class CityConfig:
    seed: int = 42
    min_angle: float = 60.0
    max_degree: int = 4
    city_probability: float = 0.5
    inner_city_density_floor: float = 0.85
    city_inset: float = 0.10
    noise_scale: float = 4.0
    split_number: float = 3.5
    outer_split_number: float = 1.5
    levels: list[LevelConfig] = field(default_factory=lambda: [
        LevelConfig(
            clearance=80.0,
            extension_range=(90.0, 150.0),
            connection_radius=160.0,
            split_distance=80.0,
            num_candidates=14,
        ),
        LevelConfig(
            clearance=35.0,
            extension_range=(40.0, 65.0),
            connection_radius=70.0,
            split_distance=35.0,
            num_candidates=14,
        ),
        LevelConfig(
            clearance=15.0,
            extension_range=(18.0, 30.0),
            connection_radius=32.0,
            split_distance=0.0,
            num_candidates=12,
        ),
    ])