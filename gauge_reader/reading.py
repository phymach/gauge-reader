"""Keypoints -> gauge reading by angle interpolation.

Image coordinates: x right, y down. Angles are measured with atan2(dy, dx),
so increasing angle is clockwise on screen.
"""
from __future__ import annotations

import math
from typing import Sequence

from .config import GaugeSpec

KP_CENTER, KP_TIP, KP_MIN, KP_MAX = 0, 1, 2, 3
KEYPOINT_NAMES = ["center", "tip", "min", "max"]


def _angle(c, p) -> float:
    return math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360.0


def _sweep(a_from: float, a_to: float, direction: str) -> float:
    d = (a_to - a_from) % 360.0
    return d if direction == "cw" else (-d) % 360.0


def sweep_degrees(kpts: Sequence[Sequence[float]], direction: str) -> float:
    """Angle swept from the min mark to the max mark."""
    c = kpts[KP_CENTER]
    return _sweep(_angle(c, kpts[KP_MIN]), _angle(c, kpts[KP_MAX]), direction)


def compute_reading(kpts: Sequence[Sequence[float]], spec: GaugeSpec) -> float:
    c = kpts[KP_CENTER]
    a_min = _angle(c, kpts[KP_MIN])
    s_max = _sweep(a_min, _angle(c, kpts[KP_MAX]), spec.direction)
    s_tip = _sweep(a_min, _angle(c, kpts[KP_TIP]), spec.direction)
    if s_max <= 0.0:
        return spec.min_value
    if s_tip > s_max:  # tip in the blank gap: clamp to the nearer end
        gap = 360.0 - s_max
        return spec.max_value if (s_tip - s_max) < gap / 2.0 else spec.min_value
    return spec.min_value + (s_tip / s_max) * (spec.max_value - spec.min_value)
