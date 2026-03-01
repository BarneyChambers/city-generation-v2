"""Background chunk generation using a process pool."""
from __future__ import annotations

import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

from config import CityConfig, LevelConfig, WORKER_PROCESSES, MAX_IN_FLIGHT
from chunk.chunk_types import ChunkData
from chunk.chunk_gen import build_chunk

InFlightKey = Tuple[int, int, int]  # (version, cx, cy)
CompletedItem = Tuple[int, int, int, ChunkData, float]  # (version, cx, cy, data, ms)
LevelSnapshot = Tuple[float, float, float, float, float, int]
ConfigSnapshot = Tuple[
    int, float, int, float, float, float, float, float, float, Tuple[LevelSnapshot, ...],
]


def _to_snapshot(config: CityConfig) -> ConfigSnapshot:
    levels: tuple[LevelSnapshot, ...] = tuple(
        (
            float(level.clearance),
            float(level.extension_range[0]),
            float(level.extension_range[1]),
            float(level.connection_radius),
            float(level.split_distance),
            int(level.num_candidates),
        )
        for level in config.levels
    )
    return (
        int(config.seed),
        float(config.min_angle),
        int(config.max_degree),
        float(config.city_probability),
        float(config.inner_city_density_floor),
        float(config.city_inset),
        float(config.noise_scale),
        float(config.split_number),
        float(config.outer_split_number),
        levels,
    )


def _from_snapshot(snapshot: ConfigSnapshot) -> CityConfig:
    (
        seed,
        min_angle,
        max_degree,
        city_probability,
        inner_city_density_floor,
        city_inset,
        noise_scale,
        split_number,
        outer_split_number,
        levels_snapshot,
    ) = snapshot
    levels = [
        LevelConfig(
            clearance=clearance,
            extension_range=(ext_min, ext_max),
            connection_radius=connection_radius,
            split_distance=split_distance,
            num_candidates=num_candidates,
        )
        for (
            clearance,
            ext_min,
            ext_max,
            connection_radius,
            split_distance,
            num_candidates,
        ) in levels_snapshot
    ]
    return CityConfig(
        seed=seed,
        min_angle=min_angle,
        max_degree=max_degree,
        city_probability=city_probability,
        inner_city_density_floor=inner_city_density_floor,
        city_inset=city_inset,
        noise_scale=noise_scale,
        split_number=split_number,
        outer_split_number=outer_split_number,
        levels=levels,
    )


def _build_job(
    global_seed: int,
    cx: int,
    cy: int,
    config_snapshot: ConfigSnapshot,
) -> Tuple[ChunkData, float]:
    start = time.perf_counter()
    config = _from_snapshot(config_snapshot)
    data = build_chunk(global_seed, cx, cy, config)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return data, elapsed_ms


class ChunkWorkerPool:
    """Process-pool background chunk generator with version tracking."""

    def __init__(self, workers: Optional[int] = None,
                 max_in_flight: Optional[int] = None) -> None:
        n = max(1, workers if workers is not None else WORKER_PROCESSES)
        self._max_in_flight = max(1, max_in_flight or MAX_IN_FLIGHT)
        self._executor = ProcessPoolExecutor(max_workers=n)
        self._in_flight: Dict[InFlightKey, Future[Tuple[ChunkData, float]]] = {}

    def submit(
        self,
        version: int,
        global_seed: int,
        config: CityConfig,
        coord: Tuple[int, int],
    ) -> bool:
        cx, cy = coord
        key: InFlightKey = (version, cx, cy)
        if key in self._in_flight:
            return False
        if len(self._in_flight) >= self._max_in_flight:
            return False
        snapshot = _to_snapshot(config)
        self._in_flight[key] = self._executor.submit(
            _build_job, global_seed, cx, cy, snapshot,
        )
        return True

    def has_in_flight(self, version: int, coord: Tuple[int, int]) -> bool:
        return (version, coord[0], coord[1]) in self._in_flight

    def poll_completed(self, budget: int) -> List[CompletedItem]:
        if budget <= 0:
            return []
        completed: List[CompletedItem] = []
        for key, future in list(self._in_flight.items()):
            if len(completed) >= budget:
                break
            if not future.done():
                continue
            version, cx, cy = key
            del self._in_flight[key]
            if future.cancelled():
                continue
            try:
                chunk_data, elapsed_ms = future.result()
            except Exception:
                continue
            completed.append((version, cx, cy, chunk_data, elapsed_ms))
        return completed

    def clear_tracking(self) -> None:
        for future in self._in_flight.values():
            future.cancel()
        self._in_flight.clear()

    def in_flight_count(self) -> int:
        return len(self._in_flight)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)