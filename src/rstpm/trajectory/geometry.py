"""Geodesic helpers for filters and trajectory logic."""

from __future__ import annotations

import math

from rstpm.domain import constants as C


def haversine_meters(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """
    Great-circle distance between two WGS84 points in meters.

    Uses ``EARTH_MEAN_RADIUS_METERS`` from domain constants.
    """
    r = C.EARTH_MEAN_RADIUS_METERS
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return r * c


def euclidean_approx_meters(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Small-area flat approximation (meters); for stay detection radius checks."""
    mid_lat = math.radians((lat1 + lat2) / 2.0)
    r = C.EARTH_MEAN_RADIUS_METERS
    dx = math.radians(lon2 - lon1) * r * math.cos(mid_lat)
    dy = math.radians(lat2 - lat1) * r
    return math.hypot(dx, dy)
