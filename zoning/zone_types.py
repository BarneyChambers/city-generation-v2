"""Zone type definitions, adjacency weights, target proportions, and
distance-from-center weight functions for block assignment.

Based on https://zero.re/worldsmith/blockassign/
"""
from __future__ import annotations

import enum
import math
from typing import Callable


class ZoneType(enum.IntEnum):
    CITY_CENTER = 0
    MIXED_RES_COM = 1
    HIGH_RES = 2
    MED_RES = 3
    LOW_RES = 4
    COMMERCIAL = 5
    INDUSTRIAL = 6
    BUSINESS = 7
    PARK = 8


NUM_ZONES = len(ZoneType)

ZONE_NAMES: dict[ZoneType, str] = {
    ZoneType.CITY_CENTER: "City Center",
    ZoneType.MIXED_RES_COM: "Mixed Res/Com",
    ZoneType.HIGH_RES: "High-Density Res",
    ZoneType.MED_RES: "Medium-Density Res",
    ZoneType.LOW_RES: "Low-Density Res",
    ZoneType.COMMERCIAL: "Commercial",
    ZoneType.INDUSTRIAL: "Industrial",
    ZoneType.BUSINESS: "Business",
    ZoneType.PARK: "Park",
}

ZONE_COLORS: dict[ZoneType, tuple[int, int, int, int]] = {
    ZoneType.CITY_CENTER: (218, 165, 32, 100),
    ZoneType.MIXED_RES_COM: (205, 133, 120, 90),
    ZoneType.HIGH_RES: (210, 105, 90, 90),
    ZoneType.MED_RES: (225, 140, 120, 85),
    ZoneType.LOW_RES: (240, 175, 155, 80),
    ZoneType.COMMERCIAL: (100, 140, 210, 90),
    ZoneType.INDUSTRIAL: (150, 140, 120, 90),
    ZoneType.BUSINESS: (160, 120, 190, 90),
    ZoneType.PARK: (90, 180, 100, 90),
}

# ── Symmetric adjacency weight table ──────────────────────────────────
# Higher values → more likely to be adjacent. Negative → repulsion.
# Only the upper triangle is specified; lookups are symmetric.

_CC = ZoneType.CITY_CENTER
_MX = ZoneType.MIXED_RES_COM
_HR = ZoneType.HIGH_RES
_MR = ZoneType.MED_RES
_LR = ZoneType.LOW_RES
_CO = ZoneType.COMMERCIAL
_IN = ZoneType.INDUSTRIAL
_BU = ZoneType.BUSINESS
_PK = ZoneType.PARK

_RAW_ADJACENCY: dict[tuple[ZoneType, ZoneType], float] = {
    # self-adjacency (clustering)
    (_CC, _CC): 25, (_MX, _MX): 20, (_HR, _HR): 25, (_MR, _MR): 22,
    (_LR, _LR): 20, (_CO, _CO): 22, (_IN, _IN): 25, (_BU, _BU): 20,
    (_PK, _PK): 2,
    # city center cross
    (_CC, _MX): 10, (_CC, _HR): 8, (_CC, _MR): 3, (_CC, _LR): -2,
    (_CC, _CO): 10, (_CC, _IN): -8, (_CC, _BU): 12, (_CC, _PK): 4,
    # mixed res/com cross
    (_MX, _HR): 8, (_MX, _MR): 6, (_MX, _LR): 2,
    (_MX, _CO): 10, (_MX, _IN): -5, (_MX, _BU): 8, (_MX, _PK): 5,
    # high-density residential cross
    (_HR, _MR): 8, (_HR, _LR): 2,
    (_HR, _CO): 5, (_HR, _IN): -10, (_HR, _BU): 4, (_HR, _PK): 6,
    # medium-density residential cross
    (_MR, _LR): 8,
    (_MR, _CO): 4, (_MR, _IN): -8, (_MR, _BU): 2, (_MR, _PK): 8,
    # low-density residential cross
    (_LR, _CO): 2, (_LR, _IN): -6, (_LR, _BU): 0, (_LR, _PK): 10,
    # commercial cross
    (_CO, _IN): 3, (_CO, _BU): 8, (_CO, _PK): 3,
    # industrial cross
    (_IN, _BU): 2, (_IN, _PK): -3,
    # business cross
    (_BU, _PK): 3,
}

ADJACENCY: dict[tuple[ZoneType, ZoneType], float] = {}
for (a, b), w in _RAW_ADJACENCY.items():
    ADJACENCY[(a, b)] = w
    ADJACENCY[(b, a)] = w


def adjacency_weight(zone_a: ZoneType, zone_b: ZoneType) -> float:
    return ADJACENCY.get((zone_a, zone_b), 0.0)


# ── Target proportions (should sum to 1.0) ───────────────────────────

TARGET_PROPORTIONS: dict[ZoneType, float] = {
    ZoneType.CITY_CENTER: 0.05,
    ZoneType.MIXED_RES_COM: 0.10,
    ZoneType.HIGH_RES: 0.12,
    ZoneType.MED_RES: 0.18,
    ZoneType.LOW_RES: 0.15,
    ZoneType.COMMERCIAL: 0.15,
    ZoneType.INDUSTRIAL: 0.10,
    ZoneType.BUSINESS: 0.07,
    ZoneType.PARK: 0.08,
}


# ── Distance-from-center weight functions ────────────────────────────
# d is the normalized distance from the chunk center: 0 = center, 1 = edge.
# Returns a positive multiplier (0 means "cannot appear here").

def _city_center_dist(d: float) -> float:
    if d < 0.20:
        return 2.0
    if d < 0.40:
        return 1.5 - 2.5 * (d - 0.20)
    return 0.1

def _mixed_dist(d: float) -> float:
    if d < 0.15:
        return 1.5
    if d < 0.50:
        return 1.2
    return 0.8

def _high_res_dist(d: float) -> float:
    if d < 0.25:
        return 1.3
    return 1.0

def _med_res_dist(_d: float) -> float:
    return 1.0

def _low_res_dist(d: float) -> float:
    if d < 0.30:
        return 0.5
    return 1.0 + 0.5 * min(1.0, (d - 0.30) / 0.40)

def _commercial_dist(d: float) -> float:
    if d < 0.15:
        return 1.3
    return 1.0

def _industrial_dist(d: float) -> float:
    if d < 0.40:
        return 0.05
    return min(1.0, (d - 0.40) / 0.30)

def _business_dist(d: float) -> float:
    if d < 0.10:
        return 1.5
    if d < 0.50:
        return 1.0
    return 0.6

def _park_dist(_d: float) -> float:
    return 1.0


DISTANCE_FUNCTIONS: dict[ZoneType, Callable[[float], float]] = {
    ZoneType.CITY_CENTER: _city_center_dist,
    ZoneType.MIXED_RES_COM: _mixed_dist,
    ZoneType.HIGH_RES: _high_res_dist,
    ZoneType.MED_RES: _med_res_dist,
    ZoneType.LOW_RES: _low_res_dist,
    ZoneType.COMMERCIAL: _commercial_dist,
    ZoneType.INDUSTRIAL: _industrial_dist,
    ZoneType.BUSINESS: _business_dist,
    ZoneType.PARK: _park_dist,
}
