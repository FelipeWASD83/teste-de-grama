"""World constants shared by Python and the GLSL (shaders.py bakes them into the source).

The field is a square of GRID x GRID tiles of TILE meters. Every tile owns NMAX candidate blades that are never
stored: a blade is just (tile, index), and everything about it (position, height, lean, width, colour) comes from
a hash of that pair. Thinning by distance keeps the first `count` indices of the tile, so the LODs are stable
(a blade that survives at 40 m is the same blade you saw at 10 m).
"""
from __future__ import annotations

import math

TILE = 2.0                  # meters per tile side
GRID = 512                  # tiles per side -> 1024 m x 1024 m of field
NMAX = 2048                 # candidate blades per tile (512 per m2 before the density multiplier)
CAP = 3_000_000             # instance slots per LOD mesh (the compute pass clamps and reports it)
SEG0 = 5                    # segments of the near blade mesh (LOD0); LOD1 has 2, LOD2 has 1
VERTS = (2 * SEG0 + 1, 5, 3)  # triangle-strip vertices per blade for each LOD
HALF = TILE * GRID / 2.0    # half side of the field in meters
WALK_LIMIT = HALF - 70.0    # the player cannot go further than this from the center


def terrain_height(x: float, z: float) -> float:
    """Gentle rolling hills. Must stay identical to `terrainH` in the GLSL (shaders.COMMON)."""
    return (2.4 * math.sin(x * 0.0113 + 1.3) * math.sin(z * 0.0137 + 0.7)
            + 1.3 * math.sin(x * 0.0271 + z * 0.0213 + 2.0)
            + 0.45 * math.sin(x * 0.0613 - z * 0.0527 + 0.4))


def lod_keep(d: float, near: float, falloff: float, enabled: bool = True) -> float:
    """Fraction of blades that survive at distance d (mirror of `lodKeep` in the GLSL)."""
    if not enabled:
        return 1.0
    return max((near / max(d, near)) ** falloff, 1.0 / 512.0)
