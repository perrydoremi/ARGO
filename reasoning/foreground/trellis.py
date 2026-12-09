"""The trellis of a row as the layout records it: posts, anchors, wires and the irrigation line (the foreground
infrastructure of the paper). The masks here cut it out of the cloud so that the tree stages never take a post or a
wire for wood."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

PIPE_BAND_M = 0.10
CROSSING_R_M = 0.05  # a wire-slab point with wood this close above and below is a trunk crossing the wire
CROSSING_MIN_SIDE = 5


def wire_mask(P: np.ndarray, layout: dict, spare_crossings: bool = True) -> np.ndarray:
    """Points on a wire or the irrigation line. With ``spare_crossings`` a point with wood above and below it is kept."""
    slab = np.zeros(len(P), bool)
    for w in layout.get("wires", []):
        slab |= (np.abs(P[:, 2] - w["z_m"]) < 0.025) & (np.abs(P[:, 1]) < 0.06)
    if layout.get("pipe"):
        slab |= (np.abs(P[:, 2] - layout["pipe"]["z_m"]) < 0.04) & (np.abs(P[:, 1]) < PIPE_BAND_M)
    if spare_crossings and slab.any() and (~slab).any():
        other = np.flatnonzero(~slab)
        tree = cKDTree(P[other][:, :2])
        idx = np.flatnonzero(slab)
        for i in idx:
            nb = other[tree.query_ball_point(P[i, :2], CROSSING_R_M)]
            dz = P[nb, 2] - P[i, 2]
            above = int(((dz > 0.03) & (dz < 0.15)).sum())
            below = int(((dz < -0.03) & (dz > -0.15)).sum())
            if above >= CROSSING_MIN_SIDE and below >= CROSSING_MIN_SIDE:  # wood on both sides: a crossing, not a branch ending at the wire
                slab[i] = False
    return slab


def exclusion_mask(P: np.ndarray, layout: dict, radius_m: float = 0.3, spare_crossings: bool = False) -> np.ndarray:
    """Points within ``radius_m`` of a post or anchor segment, or on a wire or the pipe: never tree."""
    excl = np.zeros(len(P), bool)
    for s in layout.get("posts", []) + layout.get("anchors", []):
        a, b = np.asarray(s["base"], float), np.asarray(s["top"], float)
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((P - a) @ d) / max(L2, 1e-9), -0.1, 1.1)
        dist = np.linalg.norm(P - (a + t[:, None] * d), axis=1)
        excl |= dist < radius_m
    excl |= wire_mask(P, layout, spare_crossings=spare_crossings)
    return excl
