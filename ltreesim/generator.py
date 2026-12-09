"""Tree generation: new apple trees blended from scanned ones, and the wood mesh of a tree.

The shapes come from 24 apple trees scanned at Cornell (``ltreesim/data/scans``, named in its ``sources.txt``). A scan
gives a trunk centerline, the attachment heights and every branch's centerline with its radii. For one seed the
generator blends the trunks of a few scans and builds a pool of candidate branches by averaging scanned branches of
similar height. It attaches candidates along the trunk at the scans' attachment heights and rotates or removes
branches that overlap. Then it grows child branches from scaled copies of their neighbours and places the buds. The
result is an intermediate tree (``ltreesim.tree``, ``t: null``): trunk, branch and bud organs and, when apples grow,
the bud -> flower -> fruit chains that ``ltreesim.fruits`` places.

The wood mesh is one closed tube per woody organ: circular cross-sections swept along its polyline with the
tree's radii. ``generate_variant`` takes a generation dict (``cohorts.Request.generation``) and writes
``tree.json``, ``tree.usd`` and the cache stamp ``meta.json``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from pxr import Sdf

from .params import height_scale
from .tree import TREE_FILENAME, Tree, arc_length, summary

SCANS_DIR = Path(__file__).resolve().parent / "data" / "scans"
#: Floor on the base radius a scanned branch is loaded with [m].
MIN_SCAN_RADIUS_M = 0.001
#: Every centerline is resampled to this many points, evenly spaced in arc length.
POINTS_PER_BRANCH = 100
#: Pool branches are stored with their base at the origin and their chord along this axis.
CHORD_AXIS = np.array([1.0, 0.0, 0.0])
#: A candidate may be attached at a height within this of its own height [m].
HEIGHT_TOLERANCE_M = 0.2
#: The attached branch is drawn from this many of the closest eligible candidates.
ATTACH_POOL = 5
#: Cap on a primary branch's length as a fraction of the trunk height: (bottom, top, decay exponent between them).
LENGTH_CAP = (0.6, 0.05, 1.2)
#: Points at a child's base that are ignored when testing overlap with its own parent line.
JUNCTION_SKIP = 10


@dataclass(frozen=True)
class ScanBranch:
    shape: np.ndarray       # [POINTS_PER_BRANCH, 3], base at the origin, chord along CHORD_AXIS
    base_radius: float      # [m]
    height: float           # distance of the base from the trunk root [m]
    direction: np.ndarray   # unit chord direction in the scan's frame


@dataclass(frozen=True)
class Scan:
    trunk_points: np.ndarray       # [POINTS_PER_BRANCH, 3] m, root at the origin, Z up
    trunk_radius: float            # base radius [m]
    attach_fractions: np.ndarray   # branch attachment heights as fractions of the trunk top
    branches: tuple


@dataclass(frozen=True)
class Candidate:
    points: np.ndarray   # base at the origin, world orientation
    radii: np.ndarray
    height: float


# ------------------------------------------------------------------ geometry


def resample(points, n: int) -> np.ndarray:
    """``n`` points evenly spaced in arc length along a polyline."""
    pts = np.asarray(points, dtype=float)
    s = arc_length(pts)
    s_new = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(s_new, s, pts[:, k]) for k in range(3)], axis=1)


def rotation_between(a, b) -> np.ndarray:
    """Rotation matrix taking unit vector ``a`` onto unit vector ``b``."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    v = np.cross(a, b)
    s, c = float(np.linalg.norm(v)), float(np.dot(a, b))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = v / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def rotate_z(points, angle: float, about) -> np.ndarray:
    """Rotate points about a vertical axis through ``about``."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    about = np.asarray(about, dtype=float)
    return (np.asarray(points, dtype=float) - about) @ R.T + about


def polyline_length(points) -> float:
    return float(arc_length(points)[-1])


def chord_direction(points) -> np.ndarray:
    d = np.asarray(points[-1], dtype=float) - np.asarray(points[0], dtype=float)
    return d / max(float(np.linalg.norm(d)), 1e-12)


def linear_radii(points, base: float, tip: float) -> np.ndarray:
    """Radii falling linearly with arc length from ``base`` to ``tip`` (never rising)."""
    s = arc_length(points)
    return base + (min(tip, base) - base) * s / max(float(s[-1]), 1e-9)


def overlaps(pts_a, radii_a, pts_b, radii_b) -> bool:
    """Whether any point of one branch lies within the summed radii of any point of the other."""
    d = np.linalg.norm(np.asarray(pts_a)[:, None, :] - np.asarray(pts_b)[None, :, :], axis=2)
    return bool(np.any(d < np.asarray(radii_a)[:, None] + np.asarray(radii_b)[None, :]))


# --------------------------------------------------------------------- scans


def _load_scan(path: Path) -> Scan:
    """One scan file. The radii along each branch's centerline are read from ``branch_points_radius`` and the
    attachment heights from ``branch_internode_ratio``."""
    raw = json.loads(path.read_text())
    to_m = 0.01 if raw.get("units", "cm") == "cm" else 1.0
    radii_lists = raw.get("branch_points_radius")
    fractions = raw.get("branch_internode_ratio")
    if radii_lists is None or fractions is None:
        raise ValueError(f"{path.name}: needs branch_points_radius and branch_internode_ratio")
    branches = []
    for pts, radii in zip(raw["branch_points"], radii_lists):
        pts = resample(np.asarray(pts, dtype=float) * to_m, POINTS_PER_BRANCH)
        base = pts[0]
        direction = chord_direction(pts)
        shape = (pts - base) @ rotation_between(direction, CHORD_AXIS).T
        branches.append(ScanBranch(shape=shape, base_radius=max(float(radii[0]) * to_m, MIN_SCAN_RADIUS_M),
                                   height=float(np.linalg.norm(base)), direction=direction))
    return Scan(trunk_points=resample(np.asarray(raw["trunk_points"], dtype=float) * to_m, POINTS_PER_BRANCH),
                trunk_radius=float(raw["trunk_radius"]) * to_m,
                attach_fractions=np.sort(np.asarray(fractions, dtype=float)),   # the export lists branches in scan order
                branches=tuple(branches))


def scan_files() -> list:
    return sorted(SCANS_DIR.glob("tree*.json"), key=lambda p: (len(p.stem), p.stem))


@lru_cache(maxsize=1)
def scans() -> tuple:
    """The scanned trees, loaded once."""
    return tuple(_load_scan(p) for p in scan_files())


@lru_cache(maxsize=1)
def scans_fingerprint() -> str:
    """8-hex digest of the scan files (names and bytes). Part of every cohort id, so a change of the scans starts a
    new cache."""
    h = hashlib.sha1()
    for p in scan_files():
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:8]


# ---------------------------------------------------------------- generation


def blend_trunk(rng, tree: dict, scans_: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A new trunk. Its points are the weighted average of a few scanned trunks and its radii taper from the base radius
    of one of them to ``trunk_tip_radius_m``. The attachment heights are blended too (``branches_per_tree`` of them per
    scan)."""
    k = max(1, min(int(tree["trunks_blended"]), len(scans_)))
    idx = rng.choice(len(scans_), size=k, replace=False)
    w = rng.random(k)
    w /= w.sum()
    points = sum(wi * scans_[i].trunk_points for wi, i in zip(w, idx))
    lo, hi = tree["branches_per_tree"]
    lists = []
    for i in idx:
        n = int(rng.integers(int(lo), int(hi) + 1))
        f = scans_[i].attach_fractions
        lists.append(np.interp(np.linspace(0.0, len(f) - 1, n), np.arange(len(f)), f))
    n_max = max(len(lst) for lst in lists)
    padded = np.stack([np.pad(lst, (0, n_max - len(lst)), mode="edge") for lst in lists])
    fractions = np.average(padded, axis=0, weights=w)
    base = scans_[int(rng.choice(idx))].trunk_radius
    tip = rng.uniform(*tree["trunk_tip_radius_m"])
    return points, linear_radii(points, base, tip), fractions


def branch_pool(rng, tree: dict, pool: list) -> list:
    """``candidate_branches`` new branches. Each averages ``blend_count`` of the ``blend_pool_size`` scanned branches
    closest to a random height and takes the direction of one of them. It gets a radius offset and a length scale that
    both fade with height, and it tapers to ``branch_tip_radius_m``."""
    heights = np.array([b.height for b in pool])
    h_lo, h_hi = float(heights.min()), float(heights.max())
    offset = rng.uniform(*tree["radius_offset_range_m"])
    length_scale = rng.uniform(*tree["branch_length_scale"])
    radius_decay, length_decay = rng.uniform(), rng.uniform()
    near_n = max(1, min(int(tree["blend_pool_size"]), len(pool)))
    blend_n = max(1, min(int(tree["blend_count"]), near_n))
    out = []
    for _ in range(int(tree["candidate_branches"])):
        h = rng.uniform(h_lo, h_hi)
        t = (h - h_lo) / max(h_hi - h_lo, 1e-9)
        radius_factor = 1.0 + radius_decay * t if offset <= 0 else 1.0 - radius_decay * t
        length_factor = 1.0 - length_decay * t
        diff = np.abs(heights - h)
        near = np.argsort(diff)[:near_n]
        chosen = rng.choice(near, size=blend_n, replace=False)
        direction = pool[int(rng.choice(near))].direction
        w = 1.0 / (diff[chosen] + 1e-6)
        w /= w.sum()
        shape = sum(wk * pool[k].shape for wk, k in zip(w, chosen))
        base_r = max(sum(wk * pool[k].base_radius for wk, k in zip(w, chosen)) + offset * radius_factor, 1e-3)
        pts = (shape @ rotation_between(CHORD_AXIS, direction).T) * (length_scale * length_factor)
        tip = rng.uniform(*tree["branch_tip_radius_m"])
        out.append(Candidate(points=pts, radii=linear_radii(pts, base_r, tip), height=h))
    return out


def attach_primaries(rng, trunk_pts, trunk_radii, fractions, candidates: list) -> list:
    """Plant a candidate at each attachment height. The candidate is one of the closest in height. It is thinner than
    the trunk there, no longer than the height-dependent cap and turned to a random azimuth."""
    z = trunk_pts[:, 2]
    z0, z_top = float(z[0]), float(z[-1])
    height = max(z_top - z0, 1e-6)
    cand_h = np.array([c.height for c in candidates])
    cap_bottom, cap_top, decay = LENGTH_CAP
    branches = []
    for f in fractions[1:]:   # the lowest attachment of a scan is the graft union, not a branch
        target = float(f) * z_top
        eligible = np.where(np.abs(cand_h - target) <= HEIGHT_TOLERANCE_M)[0]
        if not len(eligible):
            continue
        nearest = eligible[np.argsort(np.abs(cand_h[eligible] - target))[:ATTACH_POOL]]
        cand = candidates[int(rng.choice(nearest))]
        above = np.where(z >= target)[0]
        i0 = int(above[0]) if len(above) else int(np.argmax(z))
        origin, r_origin = trunk_pts[i0], float(trunk_radii[i0])
        pts, radii = cand.points.copy(), cand.radii.copy()
        while radii[0] >= r_origin:
            radii *= 0.9
        length = polyline_length(pts)
        cap = height * (cap_top + (cap_bottom - cap_top) * max(1.0 - (target - z0) / height, 0.0) ** decay)
        if length > cap:
            pts = pts * (cap / length)
        pts = rotate_z(pts, rng.uniform(0.0, 2.0 * np.pi), about=np.zeros(3)) + origin
        if pts[:, 2].min() >= z0:
            branches.append((pts, radii))
    return branches


def turned_clear(rng, pts, radii, others: list, retries: int, own_slot: int | None = None) -> tuple:
    """Turn a branch about a vertical axis through its base until it overlaps none of ``others``, with at most
    ``retries`` turns per neighbour. Returns ``(points, clear)``. The first points are ignored against
    ``others[own_slot]``, the branch's own line."""
    for j, (other_pts, other_radii) in enumerate(others):
        skip = JUNCTION_SKIP if j == own_slot else 0
        tries = 0
        while overlaps(pts[skip:], radii[skip:], other_pts, other_radii):
            if tries == retries:
                return pts, False
            tries += 1
            pts = rotate_z(pts, rng.uniform(0.0, 2.0 * np.pi), about=pts[0])
    return pts, True


def remove_overlaps(rng, branches: list, retries: int) -> list:
    """Primary branches that overlap a later one are turned about the trunk axis up to ``retries`` times, then dropped."""
    kept = []
    for i, (pts, radii) in enumerate(branches):
        pts, clear = turned_clear(rng, pts, radii, branches[i + 1:], retries)
        if clear:
            kept.append((pts, radii))
    return kept


def grow_children(rng, parents: list, trunk_pts, trunk_radii, prob: float, radius_scale_range, length_scale_range,
                  pool_size: int, start_range) -> list:
    """One child per parent (``None`` where none grows). With probability ``prob`` the child is a scaled copy of a
    differently oriented sibling that clears the trunk. It is planted part-way along the parent and is thinner than the
    parent there."""
    r_scale = rng.uniform(*radius_scale_range)
    s_scale = rng.uniform(*length_scale_range)
    dirs = [chord_direction(p[0]) if p is not None else None for p in parents]
    children = []
    for i, parent in enumerate(parents):
        if parent is None or rng.random() >= prob:
            children.append(None)
            continue
        p_pts, p_radii = parent
        p_len = polyline_length(p_pts)
        sims = []
        for j, other in enumerate(parents):
            if j == i or other is None:
                continue
            dot = float(np.dot(dirs[i], dirs[j]))
            if 0.0 < dot <= 0.8:
                sims.append((dot, j))
        sims.sort()
        order = [j for _, j in sims[:pool_size]]
        rng.shuffle(order)
        child = None
        for j in order:
            t_pts, t_radii = parents[j]
            c_pts = (t_pts - t_pts[0]) * s_scale
            c_radii = t_radii * r_scale
            while polyline_length(c_pts) >= p_len:
                c_pts = c_pts * s_scale
            lo, hi = start_range
            k = int(rng.integers(min(int(lo), len(p_pts) - 1), min(int(hi), len(p_pts) - 1) + 1))
            while c_radii[0] >= p_radii[k]:
                c_radii = c_radii * r_scale
            c_pts = c_pts + p_pts[k]
            if not overlaps(c_pts, c_radii, trunk_pts, trunk_radii):
                child = (c_pts, c_radii)
                break
        children.append(child)
    return children


def clear_children(rng, children: list, primaries: list, retries: int) -> list:
    """Children that overlap a primary branch are turned about their base up to ``retries`` times, then dropped
    (``None``). The first points against their own line are ignored."""
    out = []
    for i, child in enumerate(children):
        if child is None:
            out.append(None)
            continue
        pts, clear = turned_clear(rng, child[0], child[1], primaries, retries, own_slot=i)
        out.append((pts, child[1]) if clear else None)
    return out


def generate_tree(tree: dict, seed: int) -> Tree:
    """One intermediate tree (metres, scaled to ``mature_height_m``), reproducible from ``seed``: trunk and branches."""
    rng = np.random.default_rng(int(seed))
    scans_ = scans()
    trunk_pts, trunk_radii, fractions = blend_trunk(rng, tree, scans_)
    candidates = branch_pool(rng, tree, [b for s in scans_ for b in s.branches])
    retries = int(tree["collision_retries"])
    primaries = remove_overlaps(rng, attach_primaries(rng, trunk_pts, trunk_radii, fractions, candidates), retries)
    levels = [primaries]
    for level in range(int(tree["child_levels"])):
        children = grow_children(rng, levels[-1], trunk_pts, trunk_radii, float(tree["child_branch_prob"][level]),
                                 tree["child_radius_scale"][level], tree["child_length_scale"][level],
                                 int(tree["attach_pool_size"]), tree["child_start_index_range"])
        levels.append(clear_children(rng, children, primaries, retries))
    return assemble_tree((trunk_pts, trunk_radii), levels, scale=height_scale(tree))


def assemble_tree(trunk, levels: list, scale: float = 1.0) -> Tree:
    """The tree from the generator's level lists. ``trunk`` is ``(points, radii)`` and ``levels[0]`` lists the primary
    branches as ``(points, radii)``. Every deeper ``levels[k]`` has one slot per entry of the level above it (a child or
    ``None``). Points and radii are scaled by ``scale`` and every child's base is snapped onto its parent."""
    scale = float(scale)
    out = Tree()
    out.add("trunk", None, None, np.asarray(trunk[0], float) * scale, np.asarray(trunk[1], float) * scale)
    parent_ids: list = [0]
    for depth, entries in enumerate(levels):
        if depth == 0:
            parent_ids = [0] * len(entries)
        elif len(entries) != len(parent_ids):
            raise ValueError(f"level {depth + 1} has {len(entries)} slots, expected {len(parent_ids)}")
        next_ids: list = []
        for i, entry in enumerate(entries):
            parent_id = parent_ids[i]
            if entry is None:
                next_ids.append(None)
                continue
            if parent_id is None:
                raise ValueError(f"level {depth + 1} slot {i} has a branch but its parent slot is empty")
            pts = np.asarray(entry[0], float) * scale
            at = _fraction_of_nearest(out.pts(parent_id), pts[0])
            next_ids.append(out.add("branch", parent_id, at, pts, np.asarray(entry[1], float) * scale, snap=True))
        parent_ids = next_ids
    return out


def _fraction_of_nearest(parent_pts: np.ndarray, point) -> float:
    """Arc-length fraction of the parent point nearest ``point`` (the generator plants children on parent points)."""
    s = arc_length(parent_pts)
    k = int(np.argmin(np.linalg.norm(parent_pts - np.asarray(point, float)[None, :], axis=1)))
    return float(s[k] / s[-1]) if s[-1] > 0 else 0.0


# ---------------------------------------------------------------- leaf buds


def place_buds(tree: Tree, buds_per_cm, start_fraction: float, end_fraction: float) -> int:
    """Evenly spaced bud organs along every present branch (never the trunk), ``buds_per_cm`` of them per level between
    the start and end fractions of the branch length. This is ``growth.place_lateral_buds``, the rule the growth model
    also uses on its new shoots. Returns the number added."""
    from .growth import place_lateral_buds
    return sum(place_lateral_buds(tree, b, buds_per_cm, start_fraction, end_fraction) for b in tree.of_type("branch"))


# ---------------------------------------------------------------- wood mesh


WOOD_COLOR = (0.35, 0.23, 0.12)
#: Ring spacing along the centerline [m] by branch level (deeper levels use the last entry).
RING_SPACING_M = (0.06, 0.08, 0.10)
#: Vertices per ring by radius: (radius floor [m], segments).
RING_SEGMENTS = ((0.02, 16), (0.01, 12), (0.005, 8), (0.0, 6))


def _segments(radius: float) -> int:
    for floor, n in RING_SEGMENTS:
        if radius >= floor:
            return n
    return RING_SEGMENTS[-1][1]


def _frames(tangents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation-minimising normals and binormals along a polyline (parallel transport)."""
    t0 = tangents[0]
    seed = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n = np.cross(t0, seed)
    n /= np.linalg.norm(n)
    normals = np.empty_like(tangents)
    for i, t in enumerate(tangents):
        n = n - np.dot(n, t) * t
        norm = np.linalg.norm(n)
        if norm < 1e-9:  # tangent flipped onto the normal: restart from any perpendicular
            n = np.cross(t, seed if abs(np.dot(t, seed)) < 0.9 else np.array([0.0, 1.0, 0.0]))
            norm = np.linalg.norm(n)
        n = n / norm
        normals[i] = n
    binormals = np.cross(tangents, normals)
    return normals, binormals


def branch_tube(points, radii, level: int, tile=(0.25, 0.4)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capped tube around one branch: ``(vertices[V, 3], faces[F, 3], st[F, 3, 2])``. The texture coordinates are
    cylindrical: ``u`` runs around the branch with one repeat per ``tile[0]`` metres of circumference and ``v`` along it
    with one repeat per ``tile[1]`` metres. They are given per face corner, so the seam at ``u = 0`` wraps cleanly."""
    pts = np.asarray(points, dtype=float)
    rad = np.asarray(radii, dtype=float)
    s = arc_length(pts)
    spacing = RING_SPACING_M[min(level, len(RING_SPACING_M) - 1)]
    n_rings = int(np.clip(round(s[-1] / spacing) + 1, 3, len(pts)))
    s_new = np.linspace(0.0, s[-1], n_rings)
    centres = np.stack([np.interp(s_new, s, pts[:, k]) for k in range(3)], axis=1)
    r_new = np.maximum(np.interp(s_new, s, rad), 5e-4)
    tangents = np.gradient(centres, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    normals, binormals = _frames(tangents)
    m = _segments(float(rad[0]))
    theta = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
    rings = (centres[:, None, :] + r_new[:, None, None] * (np.cos(theta)[None, :, None] * normals[:, None, :]
                                                            + np.sin(theta)[None, :, None] * binormals[:, None, :]))
    verts = np.concatenate([rings.reshape(-1, 3), centres[[0, -1]]])
    base_c, tip_c = len(verts) - 2, len(verts) - 1
    faces = []
    for i in range(n_rings - 1):
        a, b = i * m, (i + 1) * m
        for k in range(m):
            k2 = (k + 1) % m
            faces.append((a + k, a + k2, b + k))
            faces.append((a + k2, b + k2, b + k))
    last = (n_rings - 1) * m
    for k in range(m):
        k2 = (k + 1) % m
        faces.append((base_c, k2, k))
        faces.append((tip_c, last + k, last + k2))
    faces = np.asarray(faces, dtype=np.int32)
    # u comes from the ring index (the wrapped corner takes u(m), not u(0)) and v from arc length.
    circ = 2.0 * np.pi * r_new / max(float(tile[0]), 1e-6)       # repeats around each ring
    v_ring = s_new / max(float(tile[1]), 1e-6)
    ring_of = np.minimum(faces // m, n_rings - 1)
    k_of = faces % m
    ring_of[faces >= n_rings * m] = np.where(faces[faces >= n_rings * m] == base_c, 0, n_rings - 1)
    k_of[faces >= n_rings * m] = 0
    u = k_of / m * circ[ring_of]
    wrap = (k_of == 0) & (np.max(k_of, axis=1, keepdims=True) == m - 1)   # a side face across the seam
    u = np.where(wrap, circ[ring_of], u)
    cap = faces >= n_rings * m
    u[cap] = 0.5 * circ[ring_of[cap]]
    st = np.stack([u, v_ring[ring_of]], axis=-1).astype(np.float32)
    return verts, faces, st


def wood_mesh(tree: Tree, tile=(0.25, 0.4)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every present woody organ's tube in one mesh (tree frame, metres): ``(vertices, faces, st[F, 3, 2])``."""
    verts, faces, sts, offset = [], [], [], 0
    for oid in tree.woody():
        v, f, st = branch_tube(tree.pts(oid), tree.r(oid), tree.level(oid), tile)
        verts.append(v)
        faces.append(f + offset)
        sts.append(st)
        offset += len(v)
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(sts)


BARK_MATERIAL = "/tree/Looks/Bark"


def bind_bark(stage, assets=None) -> str | None:
    """Bind the bark texture of ``assets`` (``ltreesim.assets.OrganAssets``) to ``/tree/wood`` of an open ``tree.usd``
    stage, or remove it. Returns the texture path written (None when procedural)."""
    from pxr import UsdShade

    from .assets import relative_asset_path
    from .usd import set_attr, texture_material

    wood = stage.GetPrimAtPath("/tree/wood")
    if stage.GetPrimAtPath(BARK_MATERIAL):
        stage.RemovePrim(BARK_MATERIAL)
    if not wood:
        return None
    bark = getattr(assets, "bark", None)
    if bark is None:
        UsdShade.MaterialBindingAPI(wood).UnbindDirectBinding()
        if wood.HasAttribute("orchard:bark"):
            wood.RemoveProperty("orchard:bark")
        return None
    texture = relative_asset_path(bark, stage.GetRootLayer())
    mat = texture_material(stage, BARK_MATERIAL, texture)
    UsdShade.MaterialBindingAPI.Apply(wood).Bind(mat)
    set_attr(wood, "orchard:bark", Sdf.ValueTypeNames.String, str(bark), custom=True)
    return texture


def write_tree_usd(path, tree: Tree, color=WOOD_COLOR, assets=None) -> dict:
    """``tree.usd``: Z-up, metres, default prim ``/tree`` with the wood mesh. The mesh has cylindrical texture
    coordinates, and the bark texture of ``assets`` is bound when given. Returns
    ``{"faces", "extents", "z_range", "bark"}``."""
    from pxr import Usd, UsdGeom

    from .usd import author_mesh

    tile = assets.bark_tile() if getattr(assets, "bark", None) else (0.25, 0.4)
    verts, faces, st = wood_mesh(tree, tile)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/tree")
    stage.SetDefaultPrim(root.GetPrim())
    author_mesh(stage, "/tree/wood", verts, faces, color, st=st)
    bark = bind_bark(stage, assets)
    stage.GetRootLayer().Save()
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    return {"faces": int(len(faces)),
            "extents": {"width": float(hi[0] - lo[0]), "length": float(hi[1] - lo[1]), "height": float(hi[2] - lo[2])},
            "z_range": [float(lo[2]), float(hi[2])], "bark": bark}


# ------------------------------------------------------------------ variant


def generate_variant(generation: dict, seed: int, variant_dir) -> dict:
    """Write one variant into ``variant_dir`` (``tree.json``, ``tree.usd``, ``meta.json``) and return its meta.

    The tree carries its buds (``leaves.placement``) and, when apples grow, its bud -> flower -> fruit chains
    (``fruits``) drawn from ``seed``. The apples' mesh is authored into ``tree.usd`` as well."""
    from .fruits import place_fruits, write_fruit_mesh

    variant_dir = Path(variant_dir)
    variant_dir.mkdir(parents=True, exist_ok=True)
    tree = generate_tree(generation["tree"], seed)
    placement = generation["leaves"]["placement"]
    n_buds = place_buds(tree, placement["buds_per_cm"], placement["start_fraction"], placement["end_fraction"])
    fruit_stamp = None
    if generation["fruits"]["grow"]:
        fruit_stamp = place_fruits(tree, generation["fruits"], seed)
    tree.save(variant_dir / TREE_FILENAME)
    mesh = write_tree_usd(variant_dir / "tree.usd", tree)
    counts = summary(tree)
    meta = {
        "seed": int(seed), "generation": generation, "height_scale": height_scale(generation["tree"]),
        "extents": mesh["extents"], "z_range": mesh["z_range"], "face_counts": {"wood": mesh["faces"]},
        "num_branches": counts["present"].get("trunk", 0) + counts["present"].get("branch", 0),
        "branches_per_level": branches_per_level(tree), "num_buds": n_buds,
    }
    if fruit_stamp is not None:
        meta["fruits"] = fruit_stamp
        meta["face_counts"]["fruits"] = write_fruit_mesh(variant_dir / "tree.usd", tree, generation["fruits"]["appearance"])
    (variant_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def branches_per_level(tree: Tree) -> dict:
    out: dict = {}
    for oid in tree.woody():
        key = str(tree.level(oid))
        out[key] = out.get(key, 0) + 1
    return out
