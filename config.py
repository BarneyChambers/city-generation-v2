from __future__ import annotations

from dataclasses import dataclass, field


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
            split_distance=0.0,  # last level — no further splitting
            num_candidates=12,
        ),
    ])
