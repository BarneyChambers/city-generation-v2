from __future__ import annotations

import math

import numpy as np

EPS = 1e-9


def segments_intersect(p1: np.ndarray, p2: np.ndarray,
                       p3: np.ndarray, p4: np.ndarray) -> bool:
    """Return True if segment (p1-p2) properly intersects segment (p3-p4).

    Shared endpoints are *not* considered an intersection.
    """
    d1 = p2 - p1
    d2 = p4 - p3

    cross_d = d1[0] * d2[1] - d1[1] * d2[0]

    if abs(cross_d) < EPS:
        return False  # parallel / collinear — treat as non-intersecting

    d3 = p3 - p1
    t = (d3[0] * d2[1] - d3[1] * d2[0]) / cross_d
    u = (d3[0] * d1[1] - d3[1] * d1[0]) / cross_d

    # Strict interior of both segments (exclude endpoints)
    return EPS < t < 1.0 - EPS and EPS < u < 1.0 - EPS


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return the angle in degrees between two 2-D vectors."""
    len1 = math.hypot(v1[0], v1[1])
    len2 = math.hypot(v2[0], v2[1])
    if len1 < EPS or len2 < EPS:
        return 0.0
    cos_a = np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (len1 * len2), -1.0, 1.0)
    return math.degrees(math.acos(cos_a))


def signed_area(polygon: np.ndarray) -> float:
    """Signed area of a polygon given as an Nx2 array (shoelace formula).

    Positive for counter-clockwise winding.
    """
    x = polygon[:, 0]
    y = polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test. *polygon* is Nx2."""
    x, y = point[0], point[1]
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i, 0], polygon[i, 1]
        xj, yj = polygon[j, 0], polygon[j, 1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def normalize(v: np.ndarray) -> np.ndarray:
    """Return the unit vector of *v*, or zero-vector if degenerate."""
    length = math.hypot(v[0], v[1])
    if length < EPS:
        return np.zeros(2)
    return v / length
