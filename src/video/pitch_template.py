"""Canonical pitch template: named FIFA markings in canonical meters.

Corner origin, 105x68, attack left-to-right (same frame as the loaders'
output). Names match the SN-Calibration line classes verbatim so
annotated extremities join by name with no translation table. Segments
are the single source of truth; named points derive from them.
Circles are 64-gon polylines (worst sagitta ~1 cm, stated not hidden).
Goal furniture skipped: crossbars live 2.44 m above the plane and no
planar fit may claim them. 'Goal unknown' / 'Line unknown' skipped:
unidentified by definition.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]

W, H = 105.0, 68.0
CX, CY = W / 2.0, H / 2.0
BOX_D, BOX_HW = 16.5, 40.32 / 2.0
SIX_D, SIX_HW = 5.5, 18.32 / 2.0
SPOT_D = 11.0
CIRCLE_R = 9.15


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> List[Point]:
    return [
        (cx + r * math.cos(a), cy + r * math.sin(a))
        for a in [a0 + (a1 - a0) * i / (n - 1) for i in range(n)]
    ]


def _circle(c: Point, r: float, n: int = 64) -> List[Point]:
    pts = _arc(c[0], c[1], r, 0.0, 2 * math.pi, n + 1)
    return pts[:-1]


_ARC_HALF = math.asin(math.sqrt(CIRCLE_R**2 - (SPOT_D - BOX_D) ** 2) / CIRCLE_R)

SEGMENTS: Dict[str, List[Point]] = {
    "Side line top": [(0.0, 0.0), (W, 0.0)],
    "Side line bottom": [(0.0, H), (W, H)],
    "Side line left": [(0.0, 0.0), (0.0, H)],
    "Side line right": [(W, 0.0), (W, H)],
    "Middle line": [(CX, 0.0), (CX, H)],
    "Big rect. left top": [(0.0, CY - BOX_HW), (BOX_D, CY - BOX_HW)],
    "Big rect. left main": [(BOX_D, CY - BOX_HW), (BOX_D, CY + BOX_HW)],
    "Big rect. left bottom": [(0.0, CY + BOX_HW), (BOX_D, CY + BOX_HW)],
    "Big rect. right top": [(W - BOX_D, CY - BOX_HW), (W, CY - BOX_HW)],
    "Big rect. right main": [(W - BOX_D, CY - BOX_HW), (W - BOX_D, CY + BOX_HW)],
    "Big rect. right bottom": [(W, CY + BOX_HW), (W - BOX_D, CY + BOX_HW)],
    "Small rect. left top": [(0.0, CY - SIX_HW), (SIX_D, CY - SIX_HW)],
    "Small rect. left main": [(SIX_D, CY - SIX_HW), (SIX_D, CY + SIX_HW)],
    "Small rect. left bottom": [(0.0, CY + SIX_HW), (SIX_D, CY + SIX_HW)],
    "Small rect. right top": [(W - SIX_D, CY - SIX_HW), (W, CY - SIX_HW)],
    "Small rect. right main": [(W - SIX_D, CY - SIX_HW), (W - SIX_D, CY + SIX_HW)],
    "Small rect. right bottom": [(W, CY + SIX_HW), (W - SIX_D, CY + SIX_HW)],
    "Circle central": _circle((CX, CY), CIRCLE_R),
    "Circle left": _arc(SPOT_D, CY, CIRCLE_R, -_ARC_HALF, _ARC_HALF, 16),
    "Circle right": _arc(
        W - SPOT_D, CY, CIRCLE_R, math.pi - _ARC_HALF, math.pi + _ARC_HALF, 16
    ),
}

SPOTS: Dict[str, Point] = {
    "Center mark": (CX, CY),
    "Left penalty mark": (SPOT_D, CY),
    "Right penalty mark": (W - SPOT_D, CY),
}

CIRCLES: Dict[str, Tuple[Point, float, List[Point]]] = {
    "Circle central": ((CX, CY), CIRCLE_R, SEGMENTS["Circle central"]),
    "Circle left": ((SPOT_D, CY), CIRCLE_R, SEGMENTS["Circle left"]),
    "Circle right": ((W - SPOT_D, CY), CIRCLE_R, SEGMENTS["Circle right"]),
}


def seg_intersection(a: List[Point], b: List[Point]) -> Optional[Point]:
    """First intersection of two polylines, or None. Straight segments;
    circle arcs resolve through their 64-gon form."""
    for (x1, y1), (x2, y2) in zip(a, a[1:]):
        for (x3, y3), (x4, y4) in zip(b, b[1:]):
            d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(d) < 1e-12:
                continue
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / d
            u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / d
            if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None
