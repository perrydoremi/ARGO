"""Procedural apple leaves for rendering, grown from the tree's buds.

Leaves are not organs of the tree file. Every present bud grows about ``per_bud`` leaves, seeded by the bud's id, and
their size follows the stage of the season (``leaf_scale``). A leaf is an ovate blade on a petiole, folded along the
midrib and curled at the tip, with its own size, colour, droop and twist. Leaves gather into rosettes at apples and
at random buds. They have no physics and flutter kinematically on the link of their bud. ``Leaves.show`` turns them
on or off.

The same ``LeafSet`` feeds the static ``tree.usd`` (``rewrite_static_leaves``) and the articulated asset
(``attach_leaf_pieces``).
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdShade, Vt

from .links import organ_link
from .params import Overrides, normalised, organ_block
from .tree import STEPS_PER_SEASON, TREE_FILENAME, Tree, arc_length
from .tree_visuals import link_frames, to_link_frame
from .usd import author_mesh, set_attr

LEAVES_VERSION = 3  # version of the leaf step, recorded in the cache stamp of ``meta.json``
UP = np.array([0.0, 0.0, 1.0])
#: Fraction of the blade length at which an apple leaf is widest.
WIDEST_AT = 0.368
#: Minimum lift of the blade off the surface of the twig it grows from.
MIN_BLADE_LIFT_DEG = 15.0


@dataclass
class LeafPlacement(Overrides):
    """The request's ``leaves.placement`` block (hashed into the cohort id): the buds the generator places along
    every branch, and how many leaves each bud grows."""

    #: Buds per cm of branch on levels 1 / 2 / 3+, between the two fractions of the branch length.
    buds_per_cm: tuple = (0.3, 0.2, 0.1)
    start_fraction: float = 0.1
    end_fraction: float = 0.95
    #: Leaves per bud: its whole part for every bud, its fraction as the chance of one more. The leaves after
    #: the first are jittered along the twig within the local bud spacing.
    per_bud: float = 2.5
    #: Spur rosettes: at random buds with this probability, of this many leaves, and at every apple's bud.
    rosette_prob: float = 0.35
    per_rosette: tuple = (3, 5)
    rosette_at_fruits: bool = True

    def validate(self) -> None:
        if not self.per_bud > 0:
            raise ValueError(f"per_bud must be > 0, got {self.per_bud!r}")
        if not (0.0 <= self.start_fraction < self.end_fraction <= 1.0):
            raise ValueError("start_fraction must be < end_fraction, both within 0-1")


@dataclass
class LeafAppearance(Overrides):
    """The request's ``leaves.appearance`` block. Apple defaults (real blades 5-10 cm x 3-5.5 cm, petioles 1.5-3.5 cm)."""

    #: Blade length [m] per branch level 1 / 2 / 3+ (spur leaves are smaller).
    blade_length_m: tuple = (0.09, 0.075, 0.06)
    size_variation: float = 0.15
    aspect: float = 0.55                 # width / length
    petiole_to_blade_length: float = 0.30          # petiole length / blade length
    petiole_width_m: float = 0.0015
    petiole_angle_deg: tuple = (35.0, 60.0)   # from the twig tangent
    spiral_angle_deg: float = 137.5
    spiral_angle_variation_deg: float = 20.0
    droop_deg: tuple = (10.0, 45.0)      # blade dips below the petiole line
    twist_deg: float = 25.0              # roll of the blade about its midrib
    fold_deg: float = 20.0               # V fold along the midrib
    tip_curl_fraction: float = 0.08               # tip dips by curl * L
    rosette_leaf_scale: float = 0.85
    color_hsv: tuple = (0.31, 0.72, 0.36)
    hue_variation: float = 0.03
    saturation_variation: float = 0.10
    brightness_variation: float = 0.08
    pale_leaf_fraction: float = 0.08          # yellowing / young leaves
    petiole_color: tuple = (0.36, 0.40, 0.14)
    blade_segments: int = 5
    double_sided: bool = True
    twig_clearance_m: float = 0.001

    def blade_length(self, level: int) -> float:
        lengths = list(self.blade_length_m)
        return float(lengths[min(max(int(level) - 1, 0), len(lengths) - 1)])


@dataclass
class Leaves:
    """The request's ``leaves`` block: whether leaves are shown (a render setting, applied in place), where the buds
    are (``placement``, part of the generated tree) and how the leaves look."""

    show: bool = False
    placement: LeafPlacement = field(default_factory=LeafPlacement)
    appearance: LeafAppearance = field(default_factory=LeafAppearance)

    @classmethod
    def from_request(cls, block: dict | None, warn=None) -> "Leaves":
        return organ_block(cls, block, warn)

    def to_dict(self) -> dict:
        return normalised(self)


@dataclass
class LeafSet:
    """Every leaf's frame plus the merged mesh (tree frame, metres)."""

    bud: np.ndarray           # [N] the bud organ each leaf grows from
    branch: np.ndarray        # [N]
    s: np.ndarray             # [N] arc position on the branch (after clustering)
    level: np.ndarray         # [N]
    attach: np.ndarray        # [N, 3] petiole start on the bark
    base: np.ndarray          # [N, 3] blade base (petiole end)
    length: np.ndarray        # [N]
    width: np.ndarray         # [N]
    area: np.ndarray          # [N] blade triangle area
    normal: np.ndarray        # [N, 3] blade up-normal
    direction: np.ndarray     # [N, 3] blade midrib direction
    color: np.ndarray         # [N, 3]
    clustered: np.ndarray     # [N] bool
    points: np.ndarray        # [V, 3]
    faces: np.ndarray         # [F, 3]
    st: np.ndarray            # [V, 2]
    face_color: np.ndarray    # [F, 3]
    face_leaf: np.ndarray     # [F]
    vert_leaf: np.ndarray     # [V]
    buds: int = 0             # buds of the tree before per_bud

    @property
    def count(self) -> int:
        return int(len(self.branch))


# ------------------------------------------------------------------ template


def width_profile(v) -> np.ndarray:
    """Ovate outline: half-width / max half-width along the blade (0 at both ends)."""
    v = np.clip(np.asarray(v, dtype=float), 0.0, 1.0)
    a, b = 0.7, 1.2
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (v / WIDEST_AT) ** a * ((1.0 - v) / (1.0 - WIDEST_AT)) ** b
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)


@lru_cache(maxsize=8)
def blade_template(n: int, fold_deg: float, tip_curl_fraction: float):
    """Unit blade (L = W = 1) in local coordinates.

    Returns ``(xy[V, 2], z_fold[V], z_curl[V], faces[F, 3], st[V, 2])``.
    ``x`` runs across (scaled by W) and ``y`` along the midrib (scaled by L).
    The fold height scales with W and the curl with L. Faces are
    counter-clockwise seen from +z (the upper face). The blade has ``3n - 1``
    vertices and ``4n - 4`` triangles.
    """
    n = max(int(n), 2)
    beta = math.radians(fold_deg)
    xy, zf, zc, st = [(0.0, 0.0)], [0.0], [0.0], [(0.5, 0.0)]
    rows = []
    for j in range(1, n):
        v = j / n
        half = 0.5 * float(width_profile(v))
        row = []
        for u in (-1.0, 0.0, 1.0):
            xy.append((u * half * math.cos(beta), v))
            zf.append(abs(u) * half * math.sin(beta))
            zc.append(-tip_curl_fraction * v * v)
            st.append(((u + 1.0) / 2.0, v))
            row.append(len(xy) - 1)
        rows.append(row)
    xy.append((0.0, 1.0))
    zf.append(0.0)
    zc.append(-tip_curl_fraction)
    st.append((0.5, 1.0))
    base, tip = 0, len(xy) - 1
    faces = []
    l1, m1, r1 = rows[0]
    faces += [(base, r1, m1), (base, m1, l1)]
    for (l0, m0, r0), (l2, m2, r2) in zip(rows, rows[1:]):
        faces += [(l0, m0, m2), (l0, m2, l2), (m0, r0, r2), (m0, r2, m2)]
    ln, mn, rn = rows[-1]
    faces += [(ln, mn, tip), (mn, rn, tip)]
    return (np.array(xy), np.array(zf), np.array(zc), np.array(faces, dtype=np.int64),
            np.array(st))


# ----------------------------------------------------------------- helpers


def _normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _perp_to(v: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Component of ``ref`` perpendicular to unit ``v`` (rows), with a fallback."""
    out = ref[None, :] - (v @ ref)[:, None] * v
    weak = np.linalg.norm(out, axis=1) < 1e-3
    if np.any(weak):
        alt = np.array([1.0, 0.0, 0.0])
        out[weak] = alt[None, :] - (v[weak] @ alt)[:, None] * v[weak]
    return _normalize(out)


def _sample_polyline(pts, rad, s_arc, s):
    """Axis point, tangent and radius at arc position ``s`` (scalar)."""
    k = int(np.clip(np.searchsorted(s_arc, s, side="right") - 1, 0, len(pts) - 2))
    span = s_arc[k + 1] - s_arc[k]
    t = float(np.clip((s - s_arc[k]) / span, 0.0, 1.0)) if span > 1e-12 else 0.0
    c = pts[k] + t * (pts[k + 1] - pts[k])
    tangent = pts[k + 1] - pts[k]
    if np.linalg.norm(tangent) < 1e-12:
        tangent = pts[min(k + 2, len(pts) - 1)] - pts[max(k - 1, 0)]
    return c, _normalize(tangent), float(np.interp(s, s_arc, rad)), k


def _capsule_clearance(points: np.ndarray, pts: np.ndarray, rad: np.ndarray, k: int) -> float:
    """Min (distance - radius) of ``points`` to the polyline spans around index ``k``."""
    lo, hi = max(k - 2, 0), min(k + 3, len(pts) - 1)
    a, b = pts[lo:hi], pts[lo + 1:hi + 1]
    r = 0.5 * (rad[lo:hi] + rad[lo + 1:hi + 1])
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    ap = points[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("psk,sk->ps", ap, ab) / ab2[None, :], 0.0, 1.0)
    closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d = np.linalg.norm(points[:, None, :] - closest, axis=2) - r[None, :]
    return float(d.min())


def _leaf_color(rng, appearance: LeafAppearance) -> np.ndarray:
    h, s, v = appearance.color_hsv
    if rng.random() < appearance.pale_leaf_fraction:
        h, s, v = rng.uniform(0.18, 0.22), max(s - 0.2, 0.0), min(v + 0.15, 1.0)
    h = (h + rng.uniform(-appearance.hue_variation, appearance.hue_variation)) % 1.0
    s = float(np.clip(s + rng.uniform(-appearance.saturation_variation, appearance.saturation_variation), 0.0, 1.0))
    v = float(np.clip(v + rng.uniform(-appearance.brightness_variation, appearance.brightness_variation), 0.0, 1.0))
    return np.array(colorsys.hsv_to_rgb(h, s, v))


# --------------------------------------------------------------- placement


def _cluster_leaves(s_sorted: np.ndarray, fruit_s: list, rng, placement: LeafPlacement):
    """Assign spur rosettes over one branch's buds (sorted by ``s``).

    Returns ``(cluster_id[n], cluster_s[n], cluster_pos[n], cluster_n[n])``:
    -1 / own ``s`` for lone leaves. Rosettes anchor at every apple's bud (nearest
    unassigned bud) and then at random buds. The leaf count never changes.
    """
    n = len(s_sorted)
    cid = np.full(n, -1, dtype=int)
    cs = s_sorted.copy()
    cpos = np.zeros(n, dtype=int)
    cn = np.ones(n, dtype=int)
    next_id = 0
    lo, hi = placement.per_rosette
    lo, hi = max(int(lo), 2), max(int(hi), int(lo))

    def take(start: int, anchor_s: float):
        nonlocal next_id
        k = int(rng.integers(lo, hi + 1))
        members = [i for i in range(start, min(start + k, n)) if cid[i] < 0]
        if len(members) < 2:
            return
        for j, i in enumerate(members):
            cid[i], cs[i], cpos[i], cn[i] = next_id, anchor_s, j, len(members)
        next_id += 1

    if placement.rosette_at_fruits:
        for s_f in sorted(fruit_s):
            free = np.where(cid < 0)[0]
            if len(free) < 2:
                break
            start = int(free[np.argmin(np.abs(s_sorted[free] - s_f))])
            take(start, float(s_f))
    i = 0
    while i < n:
        if cid[i] < 0 and rng.random() < placement.rosette_prob:
            take(i, float(s_sorted[i]))
        i += 1
    return cid, cs, cpos, cn


#: Leaf size over a season (``leaf_scale``). Leaves emerge at dormant + 0.1 with the shoots and reach 30 % of the
#: blade at bud break and 60 % at bloom. They are full from bloom + 0.5 and fall from harvest + 0.5 to harvest + 0.9.
LEAF_EMERGE_AT = 0.1
LEAF_AT_BUD_BREAK = 0.3
LEAF_AT_BLOOM = 0.6
LEAF_FULL_AT = 0.5
LEAF_FALL = (0.5, 0.9)


def leaf_scale(t: float | None) -> float:
    """Blade length multiplier at the time ``t`` (1 for an unfinished tree, drawn as in summer)."""
    if t is None:
        return 1.0
    t = float(t)
    stage = int(t // 1) % STEPS_PER_SEASON
    alpha = t - int(t // 1)
    if stage == 0:
        if alpha < LEAF_EMERGE_AT:
            return 0.0
        u = (alpha - LEAF_EMERGE_AT) / (1.0 - LEAF_EMERGE_AT)
        return LEAF_AT_BUD_BREAK * u * u * (3.0 - 2.0 * u)
    if stage == 1:
        return LEAF_AT_BUD_BREAK + (LEAF_AT_BLOOM - LEAF_AT_BUD_BREAK) * alpha * alpha * (3.0 - 2.0 * alpha)
    if stage == 2:
        if alpha >= LEAF_FULL_AT:
            return 1.0
        u = alpha / LEAF_FULL_AT
        return LEAF_AT_BLOOM + (1.0 - LEAF_AT_BLOOM) * u * u * (3.0 - 2.0 * u)
    if alpha <= LEAF_FALL[0]:
        return 1.0
    if alpha >= LEAF_FALL[1]:
        return 0.0
    u = (alpha - LEAF_FALL[0]) / (LEAF_FALL[1] - LEAF_FALL[0])
    return 1.0 - u * u * (3.0 - 2.0 * u)


def build_leaves(tree: Tree, placement: LeafPlacement | None = None,
                 appearance: LeafAppearance | None = None) -> LeafSet:
    """Place and mesh the leaves of every present bud of the tree."""
    placement = placement or LeafPlacement()
    appearance = appearance or LeafAppearance()
    season_scale = leaf_scale(tree.t)
    bud_ids = tree.of_type("bud") if season_scale > 0.02 else []
    fruit_buds = {tree.parent(tree.parent(f)) for f in tree.of_type("fruit")
                  if tree.parent(f) is not None and tree.parent(tree.parent(f)) is not None}
    n_buds = len(bud_ids)

    # One record per leaf: every bud grows about per_bud leaves, drawn from its own rng.
    scale = max(float(placement.per_bud), 0.0)
    whole, fractional = int(scale), scale - int(scale)
    by_branch: dict = {}
    for k in bud_ids:
        by_branch.setdefault(int(tree.parent(k)), []).append(k)
    leaves: list = []   # (bud id, branch id, s, replica index)
    for b in sorted(by_branch):
        group = sorted(by_branch[b], key=lambda k: float(tree[k]["at"]))
        total = tree.length(b)
        s_vals = [float(tree[k]["at"]) * total for k in group]
        spacing = max((s_vals[-1] - s_vals[0]) / (len(group) - 1) if len(group) > 1 else 0.03, 0.01)
        for k, s_k in zip(group, s_vals):
            rng = _bud_rng(k, 0)
            n = whole + (1 if fractional > 0.0 and rng.random() < fractional else 0)
            if n >= 1:
                leaves.append((k, b, s_k, 0))
            for j in range(1, n):
                leaves.append((k, b, float(np.clip(s_k + rng.uniform(-0.5, 0.5) * spacing, 0.0, total)), j))
    n_leaves = len(leaves)
    by_branch = {}
    for idx, (k, b, s_k, j) in enumerate(leaves):
        by_branch.setdefault(b, []).append(idx)

    tmpl_xy, tmpl_zf, tmpl_zc, tmpl_faces, tmpl_st = blade_template(
        appearance.blade_segments, float(appearance.fold_deg), float(appearance.tip_curl_fraction))
    n_bv, n_bf = len(tmpl_xy), len(tmpl_faces)
    verts_per_leaf, faces_per_leaf = n_bv + 4, n_bf + 2

    bud_arr = np.zeros(n_leaves, dtype=int)
    branch_arr = np.zeros(n_leaves, dtype=int)
    s_arr = np.zeros(n_leaves)
    level_arr = np.zeros(n_leaves, dtype=int)
    attach = np.zeros((n_leaves, 3))
    base = np.zeros((n_leaves, 3))
    length = np.zeros(n_leaves)
    width = np.zeros(n_leaves)
    area = np.zeros(n_leaves)
    normal = np.zeros((n_leaves, 3))
    direction = np.zeros((n_leaves, 3))
    color = np.zeros((n_leaves, 3))
    clustered = np.zeros(n_leaves, dtype=bool)
    points = np.zeros((n_leaves * verts_per_leaf, 3))
    st = np.zeros((n_leaves * verts_per_leaf, 2))
    faces = np.zeros((n_leaves * faces_per_leaf, 3), dtype=np.int64)
    face_color = np.zeros((n_leaves * faces_per_leaf, 3))
    face_leaf = np.repeat(np.arange(n_leaves), faces_per_leaf)
    vert_leaf = np.repeat(np.arange(n_leaves), verts_per_leaf)
    min_lift = math.sin(math.radians(MIN_BLADE_LIFT_DEG))

    out = 0  # leaf slot in the output arrays
    for b in sorted(by_branch):
        idxs = by_branch[b]
        pts, rad = tree.pts(b), tree.r(b)
        s_arc = arc_length(pts)
        level = tree.level(b)
        s_raw = np.array([leaves[i][2] for i in idxs])
        order = np.argsort(s_raw, kind="stable")
        idxs = [idxs[o] for o in order]
        s_sorted = np.clip(s_raw[order], 0.0, float(s_arc[-1]))
        fruit_s = [float(tree[k]["at"]) * float(s_arc[-1]) for k in by_branch_buds(tree, b) if k in fruit_buds]
        cid, cs, cpos, cn = _cluster_leaves(s_sorted, fruit_s, _bud_rng(b, 1), placement)
        for j, i in enumerate(idxs):
            k_bud, _, _, replica = leaves[i]
            rng = _bud_rng(k_bud, 2 + replica)
            in_cluster = cid[j] >= 0
            s = float(cs[j])
            c, tangent, r, k = _sample_polyline(pts, rad, s_arc, s)
            # The bud's own direction is the first leaf's roll. Replicas and rosette members step round the spiral.
            n_bud = tree.direction(k_bud)
            n0 = _perp_to(tangent[None, :], n_bud)[0]
            b0 = np.cross(tangent, n0)
            roll = replica * appearance.spiral_angle_deg
            if in_cluster:
                roll += cpos[j] * 360.0 / cn[j] + rng.uniform(-0.5, 0.5) * appearance.spiral_angle_variation_deg
            else:
                roll += rng.uniform(-1.0, 1.0) * appearance.spiral_angle_variation_deg
            roll = math.radians(roll)
            n_hat = math.cos(roll) * n0 + math.sin(roll) * b0
            L = appearance.blade_length(level) * season_scale
            L *= 1.0 + rng.uniform(-appearance.size_variation, appearance.size_variation)
            if in_cluster:
                L *= appearance.rosette_leaf_scale
            W = appearance.aspect * L
            alpha = math.radians(rng.uniform(*appearance.petiole_angle_deg) + (15.0 if in_cluster else 0.0))
            d_pet = _normalize(math.cos(alpha) * tangent + math.sin(alpha) * n_hat)
            a_pt = c + max(r - 0.0005, 0.5 * r) * n_hat
            b_pt = a_pt + appearance.petiole_to_blade_length * L * d_pet
            delta = math.radians(rng.uniform(*appearance.droop_deg))
            twist = math.radians(rng.uniform(-appearance.twist_deg, appearance.twist_deg))
            u_perp = _perp_to(d_pet[None, :], UP)[0]

            def blade_frame(dl):
                d_blade = _normalize(math.cos(dl) * d_pet - math.sin(dl) * u_perp)
                n_up = _perp_to(d_blade[None, :], UP)[0]
                n_up = n_up * math.cos(twist) + np.cross(d_blade, n_up) * math.sin(twist)
                return d_blade, _normalize(n_up)

            # Keep the blade lifting away from its twig: largest droop that satisfies it.
            for dl in np.linspace(delta, 0.0, 16):
                d_blade, n_up = blade_frame(dl)
                if float(d_blade @ n_hat) >= min_lift:
                    delta = dl
                    break
            for _attempt in range(4):
                d_blade, n_up = blade_frame(delta)
                side = np.cross(d_blade, n_up)
                blade = (b_pt[None, :] + tmpl_xy[:, 1:2] * L * d_blade[None, :]
                         + tmpl_xy[:, 0:1] * W * side[None, :]
                         + (tmpl_zf[:, None] * W + tmpl_zc[:, None] * L) * n_up[None, :])
                if _capsule_clearance(blade, pts, rad, k) >= appearance.twig_clearance_m:
                    break
                delta *= 0.5
            # Petiole strip (4 vertices, 2 triangles).
            half_w = 0.5 * appearance.petiole_width_m
            petiole = np.array([a_pt - half_w * side, a_pt + half_w * side,
                                b_pt - half_w * side, b_pt + half_w * side])
            v0 = out * verts_per_leaf
            points[v0:v0 + n_bv] = blade
            points[v0 + n_bv:v0 + n_bv + 4] = petiole
            st[v0:v0 + n_bv] = tmpl_st
            st[v0 + n_bv:v0 + n_bv + 4] = [(0.45, 0.02), (0.55, 0.02), (0.45, 0.0), (0.55, 0.0)]
            f0 = out * faces_per_leaf
            faces[f0:f0 + n_bf] = tmpl_faces + v0
            p0 = v0 + n_bv
            faces[f0 + n_bf:f0 + n_bf + 2] = [(p0, p0 + 1, p0 + 3), (p0, p0 + 3, p0 + 2)]
            col = _leaf_color(rng, appearance)
            face_color[f0:f0 + n_bf] = col
            face_color[f0 + n_bf:f0 + n_bf + 2] = appearance.petiole_color
            tri = blade[tmpl_faces]
            bud_arr[out], branch_arr[out], s_arr[out], level_arr[out] = k_bud, b, s, level
            attach[out], base[out] = a_pt, b_pt
            length[out], width[out] = L, W
            area[out] = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
            normal[out], direction[out], color[out] = n_up, d_blade, col
            clustered[out] = in_cluster
            out += 1

    keep = out
    sl_v, sl_f = slice(0, keep * verts_per_leaf), slice(0, keep * faces_per_leaf)
    return LeafSet(
        bud=bud_arr[:keep], branch=branch_arr[:keep], s=s_arr[:keep], level=level_arr[:keep],
        attach=attach[:keep], base=base[:keep], length=length[:keep],
        width=width[:keep], area=area[:keep], normal=normal[:keep], direction=direction[:keep],
        color=color[:keep], clustered=clustered[:keep], points=points[sl_v], faces=faces[sl_f],
        st=st[sl_v], face_color=face_color[sl_f], face_leaf=face_leaf[sl_f], vert_leaf=vert_leaf[sl_v],
        buds=n_buds,
    )


def _bud_rng(bud_id: int, stream: int) -> np.random.Generator:
    """The random draws of one bud (or one branch's rosettes): a fixed function of the organ id, never of the order
    the organs are visited in."""
    return np.random.default_rng([int(bud_id), int(stream), LEAVES_VERSION])


def by_branch_buds(tree: Tree, branch) -> list:
    return [k for k in tree.children(branch) if tree[k]["type"] == "bud"]


# ---------------------------------------------------------------- authoring


def create_leaf_material(stage, path: str, base_color) -> UsdShade.Material:
    """``UsdPreviewSurface`` whose diffuse colour is the mesh's per-face ``displayColor``."""
    if UsdShade.Material.Get(stage, path):
        return UsdShade.Material.Get(stage, path)
    mat = UsdShade.Material.Define(stage, path)
    reader = UsdShade.Shader.Define(stage, f"{path}/ColorReader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(
        Gf.Vec3f(*[float(c) for c in base_color]))
    result = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(result)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.4)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def base_rgb(appearance: LeafAppearance) -> tuple:
    return tuple(colorsys.hsv_to_rgb(*appearance.color_hsv))


def author_leaf_mesh(stage, path: str, points, faces, face_colors, st, double_sided: bool = True):
    return author_mesh(stage, path, np.asarray(points), np.asarray(faces),
                       np.asarray(face_colors).mean(axis=0) if len(face_colors) else (0.3, 0.6, 0.1),
                       double_sided=double_sided, face_colors=face_colors, st=st)


def leaf_stamp(leaf_set: LeafSet, appearance: LeafAppearance) -> dict:
    """The record of a leaf set for ``meta.json``."""
    return {"version": LEAVES_VERSION, "model": "procedural", "count": leaf_set.count,
            "buds": leaf_set.buds,
            "faces": int(len(leaf_set.faces)), "area_m2": round(float(leaf_set.area.sum()), 4),
            "mean_blade_length_m": round(float(leaf_set.length.mean()), 4) if leaf_set.count else 0.0,
            "clustered": int(leaf_set.clustered.sum()),
            "params": appearance.to_dict(), "warnings": []}


def rewrite_static_leaves(variant_dir, placement: LeafPlacement | None = None,
                          appearance: LeafAppearance | None = None, show: bool = True) -> dict | None:
    """Author ``/tree/leaves`` of a variant's ``tree.usd`` from the tree file's buds, replacing existing leaves.
    ``show=False`` removes them. Returns the stamp for ``meta.json["leaves"]`` (None without a tree or buds)."""
    appearance = appearance or LeafAppearance()
    variant_dir = Path(variant_dir)
    tree_path, usd_path = variant_dir / TREE_FILENAME, variant_dir / "tree.usd"
    if not (tree_path.is_file() and usd_path.is_file()):
        return None
    tree = Tree.load(tree_path)
    if not show or not tree.of_type("bud"):
        stage = Usd.Stage.Open(str(usd_path))
        root = stage.GetDefaultPrim()
        if root and stage.GetPrimAtPath(f"{root.GetPath()}/leaves"):
            stage.RemovePrim(f"{root.GetPath()}/leaves")
            stage.GetRootLayer().Save()
        return None if not tree.of_type("bud") else {"version": LEAVES_VERSION, "model": "procedural", "count": 0,
                                                     "buds": len(tree.of_type("bud")), "faces": 0, "area_m2": 0.0,
                                                     "mean_blade_length_m": 0.0, "clustered": 0, "shown": False,
                                                     "params": appearance.to_dict(), "warnings": []}
    leaf_set = build_leaves(tree, placement, appearance)
    if leaf_set.count == 0:   # buds, but no leaves at this time of the season: nothing to draw
        stage = Usd.Stage.Open(str(usd_path))
        root = stage.GetDefaultPrim()
        if root and stage.GetPrimAtPath(f"{root.GetPath()}/leaves"):
            stage.RemovePrim(f"{root.GetPath()}/leaves")
            stage.GetRootLayer().Save()
        return dict(leaf_stamp(leaf_set, appearance), shown=True)

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"cannot open {usd_path}")
    root = stage.GetDefaultPrim()
    if not root:
        raise RuntimeError(f"{usd_path} has no default prim")
    root_path = str(root.GetPath())
    leaves_path = f"{root_path}/leaves"
    layer = stage.GetRootLayer()
    if stage.GetPrimAtPath(leaves_path):
        stage.RemovePrim(leaves_path)
    mesh = author_leaf_mesh(stage, leaves_path, leaf_set.points, leaf_set.faces, leaf_set.face_color,
                            leaf_set.st, double_sided=appearance.double_sided)
    mat = create_leaf_material(stage, f"{root_path}/Looks/Leaf", base_rgb(appearance))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    set_attr(mesh.GetPrim(), "orchard:leafModel", Sdf.ValueTypeNames.String, "procedural", custom=True)
    set_attr(mesh.GetPrim(), "orchard:leafCount", Sdf.ValueTypeNames.Int, leaf_set.count, custom=True)
    set_attr(mesh.GetPrim(), "orchard:leafArea", Sdf.ValueTypeNames.Float,
              float(leaf_set.area.sum()), custom=True)
    layer.Save()
    return dict(leaf_stamp(leaf_set, appearance), shown=True)


def attach_leaf_pieces(stage, result, tree: Tree, leaf_set: LeafSet, looks_path: str,
                       appearance: LeafAppearance | None = None) -> dict:
    """Author the leaves as per-link ``links/L<k>/leaves`` pieces in the link frame (the link of each leaf's bud).

    Each piece carries the kinematic-flutter metadata the wind driver needs to
    rock every leaf about its petiole (`orchard:flutterHinge`/`flutterAxis`
    per leaf, `orchard:flutterLeaf` per vertex, all in the link frame).
    """
    appearance = appearance or LeafAppearance()
    segments = result.segments
    link_of_bud = {int(k): organ_link(tree, int(k), segments) for k in np.unique(leaf_set.bud)}
    links = [link_of_bud[int(k)] for k in leaf_set.bud]
    frames = link_frames(segments)
    mat = create_leaf_material(stage, f"{looks_path}/Leaf", base_rgb(appearance))
    link_of_face = np.array([-1 if links[i] is None else links[i] for i in leaf_set.face_leaf])
    side = np.cross(leaf_set.direction, leaf_set.normal)
    pieces = 0
    for link in np.unique(link_of_face):
        if link < 0:
            continue
        mask = link_of_face == link
        faces = leaf_set.faces[mask]
        used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
        frame = frames[int(link)]
        local = to_link_frame(leaf_set.points[used], frame)
        mesh = author_leaf_mesh(stage, f"{result.link_paths[int(link)]}/leaves", local,
                                inverse.reshape(-1, 3), leaf_set.face_color[mask], leaf_set.st[used],
                                double_sided=appearance.double_sided)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        prim = mesh.GetPrim()
        set_attr(prim, "orchard:organ", Sdf.ValueTypeNames.String, "leaves", custom=True)
        leaf_ids = np.unique(leaf_set.face_leaf[mask])
        # Flutter metadata: hinge (petiole attach) and flap axis per leaf, and
        # each vertex's piece-local leaf index. The extent is padded so rocked
        # blades never leave the authored bounds.
        local_id = {int(g): j for j, g in enumerate(leaf_ids)}
        hinges = to_link_frame(leaf_set.attach[leaf_ids], frame).astype(np.float32)
        axes = (side[leaf_ids] @ frame[1]).astype(np.float32)
        vert_local = np.array([local_id[int(g)] for g in leaf_set.vert_leaf[used]], dtype=np.int32)
        set_attr(prim, "orchard:flutterHinge", Sdf.ValueTypeNames.Float3Array,
                  Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(hinges)), custom=True)
        set_attr(prim, "orchard:flutterAxis", Sdf.ValueTypeNames.Float3Array,
                  Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(axes)), custom=True)
        set_attr(prim, "orchard:flutterLeaf", Sdf.ValueTypeNames.IntArray,
                  Vt.IntArray.FromNumpy(vert_local), custom=True)
        pad = float(leaf_set.length[leaf_ids].max()) * 0.5 if len(leaf_ids) else 0.05
        lo, hi = local.min(axis=0) - pad, local.max(axis=0) + pad
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
        pieces += 1
    root = stage.GetPrimAtPath(result.root_path)
    attr = root.GetAttribute("orchard:visualPieces")
    existing = [p for p in (attr.Get() or "").split(",") if p and not p.startswith("leaves:")] if attr else []
    set_attr(root, "orchard:visualPieces", Sdf.ValueTypeNames.String,
              ",".join(existing + [f"leaves:{pieces}"]), custom=True)
    set_attr(root, "orchard:leafModel", Sdf.ValueTypeNames.String, "procedural", custom=True)
    stamp = leaf_stamp(leaf_set, appearance)
    stamp["pieces"] = pieces
    stamp["unattached"] = sum(1 for link in links if link is None)
    return stamp
