"""Greedy flood-fill zone assignment for city blocks.

Implements the algorithm from https://zero.re/worldsmith/blockassign/:
each block's zone is chosen by neighbor votes weighted by shared border
length, adjusted by distance-from-center requirements and global target
proportion tracking.
"""
from __future__ import annotations

import math
import random
from collections import deque
from typing import Optional

import numpy as np

from graph.face import Face
from zoning.zone_types import (
    ZoneType,
    adjacency_weight,
    TARGET_PROPORTIONS,
    DISTANCE_FUNCTIONS,
)
from zoning.adjacency import build_face_adjacency


def assign_zones(
    inner_faces: list[Face],
    outer_face: Optional[Face],
    chunk_center: tuple[float, float],
    chunk_radius: float,
    rng: random.Random,
) -> dict[int, ZoneType]:
    """Assign a ZoneType to each inner face via greedy flood fill.

    Returns face_index -> ZoneType for all assignable faces.
    Faces with zero/negative area or oversized non-block faces are skipped.
    """
    if not inner_faces:
        return {}

    adj = build_face_adjacency(inner_faces, outer_face)

    face_areas: list[float] = []
    face_centroids: list[np.ndarray] = []
    for face in inner_faces:
        poly = face.polygon()
        area = abs(float(np.cross(
            poly - poly.mean(axis=0),
            np.roll(poly, -1, axis=0) - poly.mean(axis=0),
        ).sum() * 0.5)) if len(poly) >= 3 else 0.0
        face_areas.append(area)
        face_centroids.append(poly.mean(axis=0))

    positive_areas = [a for a in face_areas if a > 0]
    if not positive_areas:
        return {}

    max_assignable_area = _max_assignable_face_area(positive_areas, chunk_radius)
    eligible = {i for i, a in enumerate(face_areas) if 0.0 < a <= max_assignable_area}

    total_area = sum(face_areas[i] for i in eligible)
    if total_area <= 0:
        return {}

    area_tally: dict[ZoneType, float] = {z: 0.0 for z in ZoneType}
    assigned: dict[int, ZoneType] = {}
    remaining: set[int] = set(eligible)

    if not remaining:
        return {}

    cx, cy = chunk_center
    start = min(
        remaining,
        key=lambda i: (face_centroids[i][0] - cx) ** 2
                     + (face_centroids[i][1] - cy) ** 2,
    )

    open_list: deque[int] = deque()
    remaining.discard(start)
    open_list.append(start)

    while remaining or open_list:
        if open_list:
            fi = open_list.popleft()
        else:
            fi = remaining.pop()

        if fi in assigned:
            continue

        zone = _pick_zone(
            fi, inner_faces, face_areas, face_centroids, adj,
            assigned, area_tally, total_area,
            chunk_center, chunk_radius, rng,
        )
        assigned[fi] = zone
        area_tally[zone] += face_areas[fi]

        for neighbor_idx, _border_len in adj.get(fi, []):
            if neighbor_idx not in assigned and neighbor_idx in remaining:
                remaining.discard(neighbor_idx)
                open_list.append(neighbor_idx)

    return assigned


def _max_assignable_face_area(
    positive_areas: list[float], chunk_radius: float,
) -> float:
    """Upper area bound for a face to be considered a real city block.

    We reject giant open regions (typical of sparse-boundary chunks) by combining:
    - a robust scale estimate from the lower area quantile
    - a hard cap based on chunk area
    """
    q50 = float(np.quantile(positive_areas, 0.50))
    q95 = float(np.quantile(positive_areas, 0.95))
    chunk_area = 2.0 * chunk_radius * chunk_radius  # radius is half-diagonal
    # Keep only truly giant outliers unassignable; preserve most real blocks.
    return min(chunk_area * 0.85, max(q95 * 6.0, q50 * 40.0))


def _pick_zone(
    fi: int,
    faces: list[Face],
    face_areas: list[float],
    face_centroids: list[np.ndarray],
    adj: dict[int, list[tuple[int, float]]],
    assigned: dict[int, ZoneType],
    area_tally: dict[ZoneType, float],
    total_area: float,
    chunk_center: tuple[float, float],
    chunk_radius: float,
    rng: random.Random,
) -> ZoneType:
    weights: dict[ZoneType, float] = {z: 0.0 for z in ZoneType}

    for neighbor_idx, border_len in adj.get(fi, []):
        if neighbor_idx not in assigned:
            continue
        neighbor_zone = assigned[neighbor_idx]
        for z in ZoneType:
            weights[z] += adjacency_weight(neighbor_zone, z) * border_len

    centroid = face_centroids[fi]
    cx, cy = chunk_center
    dist = math.hypot(centroid[0] - cx, centroid[1] - cy)
    norm_dist = dist / max(chunk_radius, 1.0)
    norm_dist = min(1.0, norm_dist)

    for z in ZoneType:
        weights[z] *= DISTANCE_FUNCTIONS[z](norm_dist)

    assigned_area = sum(area_tally.values())
    remaining_total = max(total_area - assigned_area, 1.0)

    for z in ZoneType:
        target = TARGET_PROPORTIONS[z]
        target_remaining = max(0.0, target * total_area - area_tally[z])
        global_w = target_remaining / remaining_total
        weights[z] *= max(global_w, 0.01)

    for z in ZoneType:
        if weights[z] < 0:
            weights[z] = 0.0

    total_w = sum(weights.values())
    if total_w <= 0:
        # Deterministic fallback: choose highest underrepresented zone,
        # modulated by distance requirement.
        assigned_area = sum(area_tally.values())
        remaining_total = max(total_area - assigned_area, 1.0)
        best_zone = None
        best_score = -1.0
        for z in ZoneType:
            target_remaining = max(0.0, TARGET_PROPORTIONS[z] * total_area - area_tally[z])
            score = (target_remaining / remaining_total) * DISTANCE_FUNCTIONS[z](norm_dist)
            if best_zone is None or score > best_score:
                best_zone = z
                best_score = score
        return best_zone if best_zone is not None else list(ZoneType)[0]

    r = rng.random() * total_w
    cumulative = 0.0
    for z in ZoneType:
        cumulative += weights[z]
        if r <= cumulative:
            return z
    return list(ZoneType)[-1]
