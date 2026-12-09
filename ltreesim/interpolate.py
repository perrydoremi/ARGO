"""Interpolation between key stages: the tree at any t = k + alpha.

``interpolate(tree_k, tree_k1, alpha)`` derives the tree from the two key trees around it. Each organ type has its own
window inside the interval (``SCHEDULES``). An organ added in the interval starts from zero size at its ``born_at``,
and one removed keeps its record and ``removed_at``. With a calendar, a fruit between bloom and harvest takes its size
at the calendar day of ``t`` (``growth.fruit_mass_g``). The result is a derived tree (``key: false``, ``derived_from:
[k, k + 1]``), and the same ``t`` always gives the same tree.
"""

from __future__ import annotations


import numpy as np

from .growth import fruit_mass_g, fruit_radius_m
from .tree import Tree, arc_length, stage_of

#: Growth windows inside a key-to-key interval, per stage the interval starts at and per organ type. Each window is
#: (start, end) in alpha. A type without an entry grows over the whole interval.
SCHEDULES = {
    "dormant":   {"branch": (0.0, 0.9), "flower": (0.3, 0.9), "bud": (0.0, 1.0), "fruit": (0.0, 1.0), "trunk": (0.0, 1.0)},
    "bud_break": {"branch": (0.0, 1.0), "flower": (0.0, 0.5), "bud": (0.0, 1.0), "fruit": (0.0, 1.0), "trunk": (0.0, 1.0)},
    "bloom":     {"branch": (0.0, 0.45), "bud": (0.45, 0.6), "fruit": (0.0, 1.0), "flower": (0.0, 0.1), "trunk": (0.5, 1.0)},
    "harvest":   {"branch": (0.0, 1.0), "bud": (0.0, 1.0), "fruit": (0.0, 1.0), "flower": (0.0, 1.0), "trunk": (0.0, 1.0)},
}
#: Largest start offset of an organ, as a fraction of its window. An organ at the tip of its parent has none.
OFFSET_SPREAD = 0.25
MIN_SCALE = 1e-3


def smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def _offset(oid: int, rec: dict) -> float:
    """Start of this organ in its window, in [0, OFFSET_SPREAD). It is 0 at the tip of its parent and a hash of its id
    elsewhere."""
    if rec.get("at") is not None and float(rec["at"]) >= 0.999:
        return 0.0
    h = (int(oid) * 2654435761) % 1000 / 1000.0
    return OFFSET_SPREAD * h


def _progress(alpha: float, window, oid: int, rec: dict) -> float:
    start, end = window
    span = max(end - start, 1e-6)
    off = _offset(oid, rec) * span
    return smoothstep((alpha - start - off) / max(span - off, 1e-6))


def _cut_polyline(pts: np.ndarray, r: np.ndarray, length: float):
    """The prefix of a polyline of arc length ``length`` with the tip interpolated, and the radii at the kept points."""
    s = arc_length(pts)
    if length >= s[-1] - 1e-12:
        return pts, r
    if length <= 1e-9:
        d = pts[1] - pts[0]
        d = d / max(np.linalg.norm(d), 1e-12)
        return np.vstack([pts[0], pts[0] + d * 1e-4]), np.array([r[0], r[0]])
    k = int(np.searchsorted(s, length, side="right") - 1)
    u = (length - s[k]) / max(s[k + 1] - s[k], 1e-12)
    if u < 1e-9 and k >= 1:          # exactly on a polyline point: no duplicate tip
        return pts[: k + 1], r[: k + 1]
    tip = pts[k] + u * (pts[k + 1] - pts[k])
    r_tip = r[k] + u * (r[k + 1] - r[k])
    return np.vstack([pts[: k + 1], tip]), np.concatenate([r[: k + 1], [r_tip]])


def interpolate(tree_k: Tree, tree_k1: Tree, alpha: float, calendar=None) -> Tree:
    """The tree at ``t = tree_k.t + alpha`` (alpha in [0, 1]), derived from the two key trees."""
    alpha = float(alpha)
    if tree_k.t is None or tree_k1.t is None or abs(tree_k1.t - tree_k.t - 1.0) > 1e-9:
        raise ValueError("interpolate needs two consecutive key trees")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    k = float(tree_k.t)
    t = k + alpha
    windows = SCHEDULES[stage_of(k)]
    out = Tree(t=t, key=False, derived_from=[k, k + 1.0],
               physics=tree_k1.physics, ledger=tree_k1.ledger if alpha >= 1.0 else tree_k.ledger)
    if calendar is not None:
        out.day = calendar.day(t)
    for rec1 in tree_k1:
        oid = rec1["id"]
        rec0 = tree_k.organs.get(oid)
        window = windows.get(rec1["type"], (0.0, 1.0))
        p = _progress(alpha, window, oid, rec1)
        pts1, r1 = np.asarray(rec1["pts"], float), np.asarray(rec1["r"], float)
        if rec0 is None:
            # Added in the interval. It emerges at its attachment point at born_at.
            born = float(rec1["born_at"])
            if born > t + 1e-12:
                continue
            q = max(p, smoothstep((t - born) / max(k + 1.0 - born, 1e-6)))     # from zero at born_at to 1 at k + 1
            scale = max(q, MIN_SCALE)
            pts, r = _cut_polyline(pts1, r1, arc_length(pts1)[-1] * scale)
            r = r * max(scale, MIN_SCALE) if rec1["type"] in ("fruit", "flower", "bud") else r * (MIN_SCALE + (1 - MIN_SCALE) * scale)
            base = out.point_at(rec1["parent"], float(rec1["at"])) if rec1["parent"] in out.organs else pts[0]
            pts = pts - pts[0] + base
            rec = dict(rec1, pts=[[float(c) for c in q3] for q3 in pts], r=[float(v) for v in r])
        else:
            pts0, r0 = np.asarray(rec0["pts"], float), np.asarray(rec0["r"], float)
            L0, L1 = arc_length(pts0)[-1], arc_length(pts1)[-1]
            if rec0["pts"] == rec1["pts"] and rec0["r"] == rec1["r"]:
                pts, r = pts1, r1
            elif len(pts1) >= len(pts0) and np.abs(pts1[: len(pts0)] - pts0).max() < 1e-9:
                # Grown at the tip. The k+1 polyline is cut to the interpolated length and the radii lie between the two.
                pts, r = _cut_polyline(pts1, r1, L0 + (L1 - L0) * p)
                s = arc_length(pts)
                r_from0 = np.interp(np.minimum(s, arc_length(pts0)[-1]), arc_length(pts0), r0)
                r = r_from0 + (r - r_from0) * p
            else:
                # Geometry replaced (a fruit's radius, a cluster's pedicel). The radii are blended on the cut k+1 polyline.
                pts, r = _cut_polyline(pts1, r1, L0 + (L1 - L0) * p)
                r = r0[0] + (r - r0[0]) * p if len(r0) != len(r) else r0 + (r - r0) * p
            rec = dict(rec1, pts=[[float(c) for c in q3] for q3 in pts], r=[float(v) for v in r])
        if rec1["type"] == "fruit" and calendar is not None and stage_of(k) == "bloom":
            # the fruit's size at t by the expolinear model, in days after bloom (the key tree at k)
            p0, p1 = np.asarray(pts1[0], float), np.asarray(pts1[-1], float)
            d = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-12)
            rf = fruit_radius_m(fruit_mass_g(calendar.day(t) - calendar.day(k)))
            rec["pts"] = [[float(c) for c in p0], [float(c) for c in p0 + d * rf]]
            rec["r"] = [float(r1[0]), float(rf)]
        # the base follows the parent as it stands at t
        if rec["parent"] is not None and rec["parent"] in out.organs:
            base = out.point_at(rec["parent"], float(rec["at"]))
            shift = base - np.asarray(rec["pts"][0])
            if np.linalg.norm(shift) > 0:
                rec["pts"] = [[float(c) for c in (np.asarray(q3) + shift)] for q3 in rec["pts"]]
        out._insert(rec)
    return out
