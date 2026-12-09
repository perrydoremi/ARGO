"""Completion of a traced tree: the operations that take the intermediate tree of the skeletonization to an initial
axial tree that L-TreeSim can mesh and simulate.

The input is a tree file (``ltreesim.tree``, ``t: null``) whose trunk and branches were measured. The chains the
skeletonization could attach carry their parent and ``at``. The free pieces are unattached organs (``parent: null``).
``complete_traced`` runs four operations that edit the tree in place and return what they did. ``extend_leader``
continues the trunk towards a target height by at most ``LEADER_MAX_M``. Then come ``attach_fragments``,
``drop_unattached`` and ``allometric_radii``.
"""

from __future__ import annotations

import numpy as np

from .tree import WOODY, Tree, arc_length, point_on, polyline_length

# ------------------------------------------------------------------ constants
ATTACH_MAX_M = 0.35
ATTACH_ANGLE_RANGE_DEG = (20.0, 110.0)
ATTACH_RADIUS_MAX_RATIO = 0.9
ATTACH_GAP_WEIGHT = 1.0 / 0.10     #: one unit of cost per 10 cm of bridge
ATTACH_ANGLE_WEIGHT = 1.0 / 20.0   #: one unit per 20 degrees outside the plausible range
ATTACH_RADIUS_WEIGHT = 5.0
BRIDGE_STEP_M = 0.01
CHORD_M = 0.10                     #: a fragment's direction is its first 10 cm

PIPE_EXPONENT = 2.49               #: the pipe model's exponent for apple (MAppleT, Table 2), as in ``growth.pipe_radii``
MIN_RADIUS_M = 0.0015

LEADER_MIN_GAP_M = 0.10
LEADER_STEP_M = 0.03
LEADER_TIP_RADIUS_M = 0.003
LEADER_DIRECTION_M = 0.35          #: the trunk's end direction is the line fitted to its last 35 cm
LEADER_MAX_M = 0.30                #: at most this much trunk is generated. A tree missing more stays shorter.


# -------------------------------------------------------------------- helpers
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


def _tangents(pts):
    t = np.gradient(np.asarray(pts, float), axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _chord(pts, length=CHORD_M):
    """Direction of the polyline over its first ``length`` metres (its last point if shorter)."""
    pts = np.asarray(pts, float)
    s = arc_length(pts)
    k = int(np.searchsorted(s, length))
    k = min(max(k, 1), len(pts) - 1)
    return _unit(pts[k] - pts[0])


def hermite_bridge(p0, t0, p1, t1, step=BRIDGE_STEP_M) -> np.ndarray:
    """Cubic Hermite curve from ``p0`` (tangent ``t0``) to ``p1`` (tangent ``t1``), sampled every ``step``. ``p1`` is excluded."""
    d = float(np.linalg.norm(p1 - p0))
    n = max(int(np.ceil(d / step)), 2)
    u = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    return h00 * p0 + h10 * (d * t0) + h01 * p1 + h11 * (d * t1)


# ------------------------------------------------------------------ 1. leader
def leader_direction(pts) -> np.ndarray:
    """The unit direction in which a trunk ends: the line fitted to its last ``LEADER_DIRECTION_M``, from base to tip, so
    the extension continues the trunk's own lean. Only a trunk whose end points downward is turned upward (mostly
    vertical, keeping a little of its horizontal direction), because a leader does not grow down."""
    pts = np.asarray(pts, float)
    s = arc_length(pts)
    q = pts[s >= s[-1] - LEADER_DIRECTION_M]
    if len(q) < 2:
        q = pts[-2:]
    _, _, vt = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)
    d = _unit(vt[0])
    if float(d @ (q[-1] - q[0])) < 0:
        d = -d
    if d[2] <= 0.0:
        d = _unit(np.array([0.0, 0.0, 1.0]) + 0.3 * np.array([d[0], d[1], 0.0]))
    return d


def extend_leader(tree: Tree, target_top_m: float | None, max_length: float = LEADER_MAX_M) -> float:
    """Continue the trunk along its end direction (``leader_direction``) towards ``target_top_m``, by at most
    ``max_length``. Returns the length added [m]. The target is a limit, not a goal: a trunk that would need more than
    ``max_length`` to reach it ends below it."""
    tp, tr = tree.pts(0), tree.r(0)
    if target_top_m is None or target_top_m - tp[-1, 2] < LEADER_MIN_GAP_M:
        return 0.0
    d = leader_direction(tp)
    length = min((target_top_m - tp[-1, 2]) / max(float(d[2]), 1e-6), float(max_length))
    n = max(int(np.ceil(length / LEADER_STEP_M)), 1)
    steps = np.linspace(length / n, length, n)[:, None] * d[None, :]
    new_pts = tp[-1] + steps
    new_r = np.linspace(tr[-1], min(tr[-1], LEADER_TIP_RADIUS_M), n + 1)[1:]
    added = float(polyline_length(np.vstack([tp[-1:], new_pts])))
    tree.grow(0, np.vstack([tp, new_pts]), np.concatenate([tr, new_r]))
    return added


# --------------------------------------------------------------- 2. fragments
def _junction_cost(gap, angle_deg, ratio) -> float:
    lo, hi = ATTACH_ANGLE_RANGE_DEG
    c = ATTACH_GAP_WEIGHT * gap
    c += ATTACH_ANGLE_WEIGHT * (max(lo - angle_deg, 0.0) + max(angle_deg - hi, 0.0))
    c += ATTACH_RADIUS_WEIGHT * max(ratio - ATTACH_RADIUS_MAX_RATIO, 0.0)
    return float(c)


def attach_fragments(tree: Tree, max_gap: float = ATTACH_MAX_M) -> list:
    """Attach the unattached woody organs to the tree.

    Both ends of a fragment are tried against the trunk and every branch that reaches it. The Hermite bridge over the
    gap is prepended to the fragment, its radii tapering to the fragment's base radius. Returns one record per
    attachment ``{"id", "parent", "at", "gap_m", "angle_deg", "radius_ratio", "cost", "end"}``. What found no junction
    within ``max_gap`` stays unattached.
    """
    done = []
    while True:
        n_before = len(done)
        for k in sorted(tree.unattached(), key=lambda k: -tree.length(k)):
            rec = _attach_fragment(tree, k, max_gap)
            if rec is not None:
                done.append(rec)
        if len(done) == n_before:
            return done


def _attach_fragment(tree: Tree, k: int, max_gap: float) -> dict | None:
    """Make one fragment's cheapest junction on the tree (``attach_fragments``). Returns None when it has none."""
    if tree[k]["type"] not in WOODY:
        return None
    pts, rad = tree.pts(k), tree.r(k)
    on_tree = set(tree.subtree(0, present=False))          # the trunk and everything that reaches it
    cands = [c for c in tree.woody() if c in on_tree]
    best = None
    for end in ("base", "tip"):
        q, qr = (pts, rad) if end == "base" else (pts[::-1], rad[::-1])
        b, direction, r_base = q[0], _chord(q), float(qr[0])
        for c in cands:
            pp, pr = tree.pts(c), tree.r(c)
            d = np.linalg.norm(pp - b, axis=1)
            j = int(np.argmin(d))
            gap = float(d[j])
            if gap > max_gap:
                continue
            tan = _tangents(pp)[j]
            angle = float(np.degrees(np.arccos(np.clip(abs(float(tan @ direction)), -1, 1))))
            ratio = r_base / max(float(pr[j]), 1e-6)
            cost = _junction_cost(gap, angle, ratio)
            if best is None or cost < best[0]:
                best = (cost, c, j, end, gap, angle, ratio)
    if best is None:
        return None
    cost, c, j, end, gap, angle, ratio = best
    if end == "tip":
        pts, rad = pts[::-1], rad[::-1]
    pp, pr = tree.pts(c), tree.r(c)
    s = arc_length(pp)
    at = float(min(1.0, s[j] / s[-1])) if s[-1] > 0 else 0.0
    p_at = point_on(pp, at)
    t1 = _chord(pts)
    t0 = _unit(0.5 * _unit(pts[0] - p_at) + 0.5 * t1)
    bridge = hermite_bridge(p_at, t0, pts[0], t1) if gap > 1e-4 else np.zeros((0, 3))
    r_start = min(0.9 * float(pr[j]), 1.1 * float(rad[0]))
    r_bridge = np.linspace(r_start, float(rad[0]), len(bridge), endpoint=False) if len(bridge) else np.zeros(0)
    if end == "tip":
        tree.reverse(k)
    if len(bridge) == 0:
        # the fragment starts on the parent already: move its base exactly onto the polyline point
        tree.set_geometry(k, np.vstack([p_at[None, :], pts[1:]]) if len(pts) > 1 else pts, rad)
    tree.attach(k, c, at, prefix_pts=bridge, prefix_r=r_bridge)
    return {"id": k, "parent": c, "at": at, "gap_m": gap, "angle_deg": angle, "radius_ratio": ratio,
            "cost": cost, "end": end}


# ------------------------------------------------------------- 3. free pieces
def drop_unattached(tree: Tree) -> list:
    """Remove every organ that does not reach the trunk: the unattached organs and everything that hangs on them.
    Returns one record per removed piece ``{"id", "organs", "length_m"}`` (its root organ, its organs, their length)."""
    dropped = []
    for k in tree.unattached():
        organs = tree.subtree(k, present=False)
        length = float(sum(tree.length(g) for g in organs if tree[g]["type"] in WOODY))
        for g in organs:
            tree.organs.pop(g, None)
            tree._children.pop(g, None)
        dropped.append({"id": k, "organs": organs, "length_m": length})
    return dropped


# --------------------------------------------------------------- 4. allometry
def allometric_radii(tree: Tree, exponent: float = PIPE_EXPONENT, base_radius: float | None = None) -> int:
    """Pipe-model radii anchored to the trunk's measured base radius, in place. Returns the number of organs
    edited.

    ``base_radius`` defaults to the first radius of organ 0, where the skeletonization puts the trunk radius it measured
    in the cloud. The branch radii of the input are not used: the cloud does not resolve how thick a branch is. No
    radius falls below ``MIN_RADIUS_M``. Radii never grow from an organ's base to its tip, and a child is never thicker
    than its parent at the junction."""
    woody = tree.woody()
    children = {k: [c for c in tree.children(k) if tree[c]["type"] in WOODY] for k in woody}
    load = {}
    for k in sorted(woody, key=lambda k: -tree.level(k) * 10 ** 6 - k):      # children before parents
        s = arc_length(tree.pts(k))
        load[k] = np.ones(len(s))
        for c in children[k]:
            load[k][s <= float(tree[c]["at"]) * float(s[-1]) + 1e-9] += load[c][0]
    r0 = float(tree.r(0)[0] if base_radius is None else base_radius)
    total = float(load[0][0])
    for k in woody:
        tree.set_geometry(k, None, np.maximum(r0 * (load[k] / total) ** (1.0 / exponent), MIN_RADIUS_M))
    return len(woody)


# ---------------------------------------------------------------------- all
def complete_traced(tree: Tree, target_top_m: float | None = None, attach: bool = True,
                      allometry: bool = True, base_radius: float | None = None, drop: bool = True) -> dict:
    """Run the leader extension, the attachment, the removal of the free pieces and the radii on a measured
    intermediate tree, in place. Returns what was done. ``base_radius`` is the trunk's base radius when it is not the
    first radius of organ 0. ``drop=False`` keeps the pieces that found no junction (the tree then stays an unfinished
    one)."""
    base = float(tree.r(0)[0] if base_radius is None else base_radius)     # before the leader and the bridges touch any radius
    out = {"leader_added_m": extend_leader(tree, target_top_m), "attached": [], "dropped": [], "allometry": bool(allometry)}
    out["leader_short_m"] = 0.0 if target_top_m is None else max(0.0, float(target_top_m - tree.pts(0)[-1, 2]))   # what the cap left out
    if attach:
        out["attached"] = attach_fragments(tree)
    if drop:
        out["dropped"] = drop_unattached(tree)
    if allometry:
        allometric_radii(tree, base_radius=base)
        out["trunk_radius_m"] = base
    out["unattached"] = tree.unattached()
    return out
