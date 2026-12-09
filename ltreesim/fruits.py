"""Apples on the tree: the bud -> flower -> fruit chains, their mesh and their physics.

``place_fruits`` hangs apples along the branches of a tree with a density per branch level, jittered spacing and
optional clusters. Each apple is three organs: a ``bud`` on the branch pointing straight down, a ``flower`` (the
pedicel with the receptacle at its tip) and the ``fruit`` hanging from the receptacle. ``write_fruit_mesh`` draws the
fruit chains into ``tree.usd`` (``/tree/fruits``) as spheres and stems, or with an apple asset (``ltreesim.assets``)
as the stems and one referenced apple per fruit. ``FruitLoads`` and ``attach_fruit_physics`` put the apples on the
articulated tree, either on a stem joint that can release or fixed to their link (``FruitPhysics``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from .assets import OrganAssets, asset_frame, axis_rotation, organ_roll, reference_asset, to_frame
from .links import organ_link
from .params import Overrides, normalised, organ_block
from .tree import Tree, arc_length
from .tree_visuals import apply_semantics
from .usd import apply_named_api, author_mesh, color_material, quat_to_matrix, rest_frame_quat, rotate, set_attr

FRUITS_VERSION = 4  # version of the apple step, recorded in the cache stamps of ``meta.json``
STEM_COLOR = (0.25, 0.18, 0.08)
#: Radius of the receptacle at the tip of the pedicel (the pedicel is ``stem_radius_m`` thick).
RECEPTACLE_RADIUS_M = 0.003
#: Radius of the fruit bud, a stub from the branch axis to the bark.
FRUIT_BUD_RADIUS_M = 0.002
DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class FruitPlacement(Overrides):
    """The request's ``fruits.placement`` block (hashed into the cohort id): where apples grow along the branches."""

    per_cm: tuple = (0.05, 0.03, 0.0)       # apples per cm of branch for levels 1 / 2 / 3+
    start_fraction: float = 0.2             # apples start this far along the branch (0 = base)
    end_fraction: float = 0.8               # and stop here (1 = tip)
    spacing_variation: float = 0.3          # 0 = even spacing, 1 = fully random
    per_cluster: tuple = (1, 2)             # apples per attachment point [min, max]. (1, 1) = none
    cluster_spread_m: float = 0.02          # gap between the apples of a cluster along the branch
    collision_retries: int = 3              # moves tried for an apple that overlaps a branch or an apple, then dropped

    def validate(self) -> None:
        lo, hi = self.per_cluster
        if not (0.0 <= self.start_fraction < self.end_fraction <= 1.0):
            raise ValueError("start_fraction must be < end_fraction, both within 0-1")
        if int(lo) < 1 or int(hi) < int(lo):
            raise ValueError("per_cluster must be [min, max] with 1 <= min <= max")
        if int(self.collision_retries) < 0:
            raise ValueError("collision_retries must be >= 0")


@dataclass
class FruitAppearance(Overrides):
    """The request's ``fruits.appearance`` block. The sizes are organ geometry: they are hashed into the cohort id and
    stored in the tree file. The colour is applied in place."""

    radius_m: tuple = (0.04, 0.035, 0.03)   # apple radius per level
    radius_variation: float = 0.05          # +-5 % per apple
    stem_length_m: float = 0.03             # gap between the bark and the apple top (the flower's pedicel)
    stem_radius_m: float = 0.0015           # stem thickness
    color: tuple = (0.85, 0.08, 0.08)       # RGB 0-1

    def geometry(self) -> dict:
        """The fields that shape the organs (everything but the colour)."""
        return {k: v for k, v in self.to_dict().items() if k != "color"}


@dataclass
class FruitPhysics:
    """The request's ``fruits.physics`` block: how an apple hangs on and loads its link. ``phys`` on a fruit organ
    overrides ``break_force_n``, ``break_hold_s``, ``snap_force_ratio``, ``stiffness_nm_per_rad``, ``damping_nm_s_per_rad``
    and ``density_kg_m3`` (``fruit_physics_of``)."""

    #: Each apple as a rigid body on a breakable stem (True), or fixed to its
    #: branch link, adding its mass and drag there (False).
    detachable: bool = True
    #: Retention force [N] of a detachable apple's stem. The stem releases when the force on it stays above this
    #: for ``stem_break_hold_s`` (judged by the wind driver), so a one-step spike does not shed fruit. PhysX's
    #: one-step ``breakForce`` is ``stem_snap_force_ratio`` times it (0 = none).
    stem_break_force_n: float = 15.0
    stem_break_hold_s: float = 0.1
    stem_snap_force_ratio: float = 3.0
    #: The weak rotational spring of the detachable stem joint.
    stem_stiffness_nm_per_rad: float = 0.02
    stem_damping_nm_s_per_rad: float = 0.002
    #: Density of an apple. A 3.5 cm radius apple weighs about 150 g.
    density_kg_m3: float = 820.0
    #: Scales the physical radius (sphere, mass, drag) relative to the drawn
    #: one. ``min_radius_m`` floors the collider.
    radius_scale: float = 1.0
    min_radius_m: float = 0.01
    #: Contact margin for the rest-overlap filter between apples and capsules.
    rest_overlap_margin_m: float = 0.002


@dataclass
class Fruits:
    """The request's ``fruits`` block: whether apples grow, where, how they look, and their physics on the links."""

    grow: bool = False
    placement: FruitPlacement = field(default_factory=FruitPlacement)
    appearance: FruitAppearance = field(default_factory=FruitAppearance)
    physics: FruitPhysics = field(default_factory=FruitPhysics)

    @classmethod
    def from_request(cls, block: dict | None, warn=None) -> "Fruits":
        return organ_block(cls, block, warn)

    def to_dict(self) -> dict:
        return normalised(self)

    def generation(self) -> dict:
        """What of this block shapes the tree (hashed into the cohort id)."""
        return {"grow": self.grow, "placement": self.placement.to_dict(), "appearance": self.appearance.geometry()}


# ------------------------------------------------------------------ the chains


def fruit_chains(tree: Tree, present: bool = True) -> list:
    """Every ``(bud, flower, fruit)`` id triple of the tree, in fruit id order."""
    out = []
    for f in tree.of_type("fruit", present=present):
        fl = tree.parent(f)
        bud = tree.parent(fl) if fl is not None else None
        if fl is not None and bud is not None and tree[fl]["type"] == "flower" and tree[bud]["type"] == "bud":
            out.append((bud, fl, f))
    return out


def fruit_centre(tree: Tree, fruit) -> np.ndarray:
    return tree.tip(fruit)


def fruit_radius_m(tree: Tree, fruit) -> float:
    return float(tree.r(fruit)[-1])


def fruit_attach(tree: Tree, fruit) -> np.ndarray:
    """The branch axis point the apple's chain hangs from (the bud's base)."""
    bud = tree.parent(tree.parent(fruit))
    return tree.base(bud)


def _per_level(values, level: int) -> float:
    values = list(values)
    return float(values[min(max(int(level) - 1, 0), len(values) - 1)])


def branch_capsules(tree: Tree) -> tuple:
    """Every polyline span of the present woody organs as ``(a[N, 3], b[N, 3], radius[N])``."""
    a, b, r = [], [], []
    for oid in tree.woody():
        pts, rad = tree.pts(oid), tree.r(oid)
        a.append(pts[:-1])
        b.append(pts[1:])
        r.append(0.5 * (rad[:-1] + rad[1:]))
    return np.concatenate(a), np.concatenate(b), np.concatenate(r)


def branch_clearance(point, capsules) -> float:
    """Smallest gap between a point and the branch capsules (negative inside one)."""
    a, b, r = capsules
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    t = np.clip(np.einsum("ij,ij->i", point - a, ab) / ab2, 0.0, 1.0)
    closest = a + t[:, None] * ab
    return float((np.linalg.norm(point - closest, axis=1) - r).min())


def add_fruit_chain(tree: Tree, branch, at: float, radius: float, stem_length: float, stem_radius: float,
                    direction=DOWN, born_at=None) -> tuple:
    """One apple as its three organs hanging from ``branch`` at ``at`` along ``direction``. Returns their ids."""
    d = np.asarray(direction, float)
    base = tree.point_at(branch, at)
    r_branch = tree.radius_at(branch, at)
    bud_tip = base + d * r_branch
    bud = tree.add("bud", branch, at, [base, bud_tip], [FRUIT_BUD_RADIUS_M, FRUIT_BUD_RADIUS_M], born_at=born_at)
    receptacle = bud_tip + d * stem_length
    flower = tree.add("flower", bud, 1.0, [bud_tip, receptacle], [stem_radius, RECEPTACLE_RADIUS_M], born_at=born_at)
    fruit = tree.add("fruit", flower, 1.0, [receptacle, receptacle + d * radius], [stem_radius, radius], born_at=born_at)
    return bud, flower, fruit


def place_fruits(tree: Tree, fruits: dict | Fruits, seed: int) -> dict:
    """Place every apple of a tree (deterministic per seed) as bud -> flower -> fruit chains. Returns the stamp.

    Along every branch of a level with a density, apples hang straight below the bark at evenly spaced, jittered arc
    positions. A cluster's further apples hang next to the first, alternately before and after it along the branch,
    ``cluster_spread_m`` apart. An apple whose sphere overlaps a branch capsule or an apple already placed is moved
    along the branch up to ``collision_retries`` times and then dropped.
    """
    if isinstance(fruits, Fruits):
        placement, appearance = fruits.placement, fruits.appearance
    else:
        placement = FruitPlacement.from_dict(fruits.get("placement"))
        appearance = FruitAppearance.from_dict(fruits.get("appearance"))
    rng = np.random.default_rng(int(seed) * 7919 + FRUITS_VERSION)
    lo, hi = int(placement.per_cluster[0]), int(placement.per_cluster[1])
    retries = int(placement.collision_retries)
    capsules = branch_capsules(tree)
    centres, radii = [], []
    dropped = placed = 0

    def clear(centre, r) -> bool:
        if branch_clearance(centre, capsules) < r:
            return False
        if centres and np.any(np.linalg.norm(np.asarray(centres) - centre, axis=1) < np.asarray(radii) + r):
            return False
        return True

    for branch in tree.of_type("branch"):
        level = tree.level(branch)
        density = 100.0 * _per_level(placement.per_cm, level) if level >= 1 else 0.0  # per cm -> per m
        if density <= 0:
            continue
        pts, rad = tree.pts(branch), tree.r(branch)
        arc = arc_length(pts)
        total = float(arc[-1])
        s_lo, s_hi = placement.start_fraction * total, placement.end_fraction * total
        n = int((s_hi - s_lo) * density)
        spacing = (s_hi - s_lo) / max(n, 1)

        def centre_at(s, r):
            attach = np.array([np.interp(s, arc, pts[:, k]) for k in range(3)])
            r_branch = float(np.interp(s, arc, rad))
            return attach + DOWN * (r_branch + appearance.stem_length_m + r)

        for i in range(n):
            ratio = np.clip(i / max(n - 1, 1) + (rng.random() - 0.5) * placement.spacing_variation, 0.0, 1.0)
            s_first = s_lo + ratio * (s_hi - s_lo)
            k = int(rng.integers(lo, hi + 1))
            first = None   # (s, radius) of the cluster's first apple
            for j in range(k):
                r = _per_level(appearance.radius_m, level) * (1.0 + appearance.radius_variation * rng.uniform(-1.0, 1.0))
                for attempt in range(retries + 1):
                    if j == 0:
                        s = s_first if attempt == 0 else float(np.clip(
                            s_first + rng.uniform(-0.5, 0.5) * spacing, s_lo, s_hi))
                    else:
                        side, rank = (1.0 if j % 2 else -1.0), (j + 1) // 2
                        gap = first[1] + r + placement.cluster_spread_m
                        s = float(np.clip(first[0] + side * (rank + 0.5 * attempt) * gap, 0.0, total))
                    centre = centre_at(s, r)
                    if clear(centre, r):
                        break
                else:
                    dropped += 1
                    if j == 0:
                        break   # no anchor for the rest of the cluster
                    continue
                if j == 0:
                    first = (s, r)
                add_fruit_chain(tree, branch, s / total if total > 0 else 0.0, float(r), appearance.stem_length_m,
                                appearance.stem_radius_m, born_at=tree.t)
                centres.append(centre)
                radii.append(float(r))
                placed += 1
    return {"version": FRUITS_VERSION, "count": placed, "dropped": dropped, "seed": int(seed),
            "params": appearance.geometry() | placement.to_dict()}


# ---------------------------------------------------------------- meshing


def _sphere(centre, r: float, n_lon: int = 12, n_lat: int = 6):
    """UV sphere as (points, faces) with single pole vertices."""
    pts = [centre + np.array([0.0, 0.0, r])]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            pts.append(centre + r * np.array([math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi)]))
    pts.append(centre + np.array([0.0, 0.0, -r]))
    bottom = len(pts) - 1
    ring = lambda i, j: 1 + (i - 1) * n_lon + (j % n_lon)  # noqa: E731
    faces = [[0, ring(1, j + 1), ring(1, j)] for j in range(n_lon)]
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)
            faces += [[a, b, c], [a, c, d]]
    faces += [[ring(n_lat - 1, j), ring(n_lat - 1, j + 1), bottom] for j in range(n_lon)]
    return np.array(pts), np.array(faces, dtype=np.int64)


def _stem(top, bottom, r: float, n: int = 6):
    """Open cylinder between two points, as (points, faces)."""
    axis = bottom - top
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    axis = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ring = [r * (math.cos(2 * math.pi * j / n) * u + math.sin(2 * math.pi * j / n) * v) for j in range(n)]
    pts = np.array([top + o for o in ring] + [bottom + o for o in ring])
    faces = []
    for j in range(n):
        a, b, c, d = j, (j + 1) % n, n + (j + 1) % n, n + j
        faces += [[a, b, c], [a, c, d]]
    return pts, np.array(faces, dtype=np.int64)


def fruit_mesh(tree: Tree, appearance: FruitAppearance):
    """One triangle mesh for every present apple and its stem (bud base to apple top): (points, faces, face_colors)."""
    pts, faces, colors = [], [], []
    offset = 0
    for bud, flower, fruit in fruit_chains(tree):
        centre, r = fruit_centre(tree, fruit), fruit_radius_m(tree, fruit)
        attach = tree.base(bud)
        for (p, f), color in ((_sphere(centre, r), appearance.color),
                              (_stem(attach, tree.base(fruit), appearance.stem_radius_m), STEM_COLOR)):
            if not len(f):
                continue
            pts.append(p)
            faces.append(f + offset)
            colors.append(np.tile(np.asarray(color, dtype=float), (len(f), 1)))
            offset += len(p)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    return np.concatenate(pts), np.concatenate(faces), np.concatenate(colors)


def apple_placement(tree: Tree, fruit, assets: OrganAssets) -> tuple:
    """Where the apple asset goes for ``fruit``, as ``(translate, rotation, scale)``. The asset's top centre (its
    stem) sits at the receptacle and its up axis runs along the pedicel toward the branch. The asset is scaled to the
    fruit's diameter and has a roll fixed by the organ id."""
    frame = asset_frame(assets.apple)
    base, tip = tree.base(fruit), tree.tip(fruit)
    d = tip - base
    if np.linalg.norm(d) < 1e-9:
        d = DOWN
    R = axis_rotation(-d, organ_roll(fruit))
    s = 2.0 * fruit_radius_m(tree, fruit) / max(frame.width, 1e-6)
    return base - R @ (s * frame.top), R, s


def stems_mesh(tree: Tree, appearance: FruitAppearance):
    """The stems alone (bud base to apple top) as one mesh: (points, faces, face_colors)."""
    pts, faces, colors = [], [], []
    offset = 0
    for bud, flower, fruit in fruit_chains(tree):
        p, f = _stem(tree.base(bud), tree.base(fruit), appearance.stem_radius_m)
        if not len(f):
            continue
        pts.append(p)
        faces.append(f + offset)
        colors.append(np.tile(np.asarray(STEM_COLOR, dtype=float), (len(f), 1)))
        offset += len(p)
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    return np.concatenate(pts), np.concatenate(faces), np.concatenate(colors)


def write_fruit_mesh(usd_path, tree: Tree, appearance: FruitAppearance | dict | None = None,
                     assets: OrganAssets | None = None) -> int:
    """Author ``/tree/fruits`` of a variant's ``tree.usd`` from the tree's fruit chains. An existing prim is replaced, and
    without apples there is none. The prim is one mesh of spheres and stems, or with ``assets.apple`` an ``Xform`` holding
    the ``stems`` mesh and one referenced, instanceable apple per fruit (``fruit_<id>``). Returns the meshed face count."""
    if not isinstance(appearance, FruitAppearance):
        appearance = FruitAppearance.from_dict(appearance)
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root:
        raise RuntimeError(f"{usd_path} has no default prim")
    fruit_path = f"{root.GetPath()}/fruits"
    if stage.GetPrimAtPath(fruit_path):
        stage.RemovePrim(fruit_path)
    if assets is not None and assets.apple is not None:
        chains = fruit_chains(tree)
        if chains:
            scope = UsdGeom.Xform.Define(stage, fruit_path)
            set_attr(scope.GetPrim(), "orchard:organ", Sdf.ValueTypeNames.String, "fruits", custom=True)
            set_attr(scope.GetPrim(), "orchard:asset", Sdf.ValueTypeNames.String, str(assets.apple), custom=True)
            points, tris, colors = stems_mesh(tree, appearance)
            if len(tris):
                author_mesh(stage, f"{fruit_path}/stems", points, tris, STEM_COLOR, face_colors=colors)
            for _, _, fruit in chains:
                t, R, scale = apple_placement(tree, fruit, assets)
                prim = reference_asset(stage, f"{fruit_path}/fruit_{fruit}", assets.apple, t, R, scale)
                set_attr(prim, "orchard:organId", Sdf.ValueTypeNames.Int, int(fruit), custom=True)
        stage.GetRootLayer().Save()
        return int(len(tris)) if chains else 0
    points, tris, colors = fruit_mesh(tree, appearance)
    if len(tris):
        author_mesh(stage, fruit_path, points, tris, appearance.color, face_colors=colors)
    stage.GetRootLayer().Save()
    return int(len(tris))


# --------------------------------------------------------------- physics loads


def fruit_physics_of(tree: Tree, fruit, physics: FruitPhysics) -> dict:
    """The apple's stem and density values: the request's defaults under the organ's ``phys`` overrides."""
    over = tree[fruit].get("phys") or {}
    return {"break_force_n": float(over.get("break_force_n", physics.stem_break_force_n)),
            "break_hold_s": float(over.get("break_hold_s", physics.stem_break_hold_s)),
            "snap_force_ratio": float(over.get("snap_force_ratio", physics.stem_snap_force_ratio)),
            "stiffness_nm_per_rad": float(over.get("stiffness_nm_per_rad", physics.stem_stiffness_nm_per_rad)),
            "damping_nm_s_per_rad": float(over.get("damping_nm_s_per_rad", physics.stem_damping_nm_s_per_rad)),
            "density_kg_m3": float(over.get("density_kg_m3", physics.density_kg_m3))}


def fruit_radius(tree: Tree, fruit, physics: FruitPhysics) -> float:
    return max(fruit_radius_m(tree, fruit) * physics.radius_scale, physics.min_radius_m)


def fruit_mass(tree: Tree, fruit, physics: FruitPhysics) -> float:
    r = fruit_radius(tree, fruit, physics)
    return fruit_physics_of(tree, fruit, physics)["density_kg_m3"] * 4.0 / 3.0 * math.pi * r ** 3


class FruitLoads:
    """The ``organ_loads`` callback of ``build_articulated_tree``. It maps the tree's apples onto the links once the
    links exist, keeps that mapping for ``attach_fruit_physics``, and returns the point and external masses per link.
    Detachable apples load the joints as external masses and hang as bodies afterwards. Fixed ones are lumped in.
    Buds and flowers weigh nothing here."""

    def __init__(self, tree: Tree, physics: FruitPhysics | None = None):
        self.tree = tree
        self.physics = physics or FruitPhysics()
        self.fruits = [f for _, _, f in fruit_chains(tree)]
        self.links: list = []

    def __call__(self, segments):
        self.links = [organ_link(self.tree, f, segments) for f in self.fruits]
        point: dict = {}
        external: dict = {}
        target = external if self.physics.detachable else point
        for fruit, link in zip(self.fruits, self.links):
            if link is not None:
                target.setdefault(link, []).append((fruit_mass(self.tree, fruit, self.physics), fruit_centre(self.tree, fruit)))
        return point, external


# ------------------------------------------------------- physics attachment


def attach_fruit_physics(stage, result, loads: FruitLoads, material, solver, looks_path: str, appearance: FruitAppearance,
                         assets: OrganAssets | None = None) -> dict:
    """Author the apples that ``loads`` mapped onto the links: rigid bodies hung on breakable stem joints
    (``FruitPhysics.detachable``) or drawn fixed on their link. With ``assets.apple`` the sphere is the collider only
    (a render guide) and the referenced apple rides on it. Returns the fruit summary for ``meta.json``."""
    physics, tree = loads.physics, loads.tree
    segments = result.segments
    fruit_mat = color_material(stage, looks_path, "Fruit", appearance.color, roughness=0.6)
    stem_mat = color_material(stage, looks_path, "Stem", STEM_COLOR, roughness=0.9)
    root_path = result.root_path
    frames = {}
    attached = 0
    fruit_area: dict = {}
    detachable_prims: list = []
    apple_asset = assets.apple if assets is not None else None
    if physics.detachable:
        UsdGeom.Scope.Define(stage, f"{root_path}/fruits")
        UsdGeom.Scope.Define(stage, f"{root_path}/joints/fruits")
    for fruit, link in zip(loads.fruits, loads.links):
        if link is None:
            continue
        seg = segments[link]
        r = fruit_radius(tree, fruit, physics)
        centre = fruit_centre(tree, fruit)
        attach = fruit_attach(tree, fruit)
        if link not in frames:
            q = rest_frame_quat(seg.direction)
            frames[link] = (np.asarray(seg.midpoint, dtype=float), q, quat_to_matrix(q))
        mid, q, R = frames[link]
        fruit_area[link] = fruit_area.get(link, 0.0) + math.pi * r * r
        attached += 1
        mass = fruit_mass(tree, fruit, physics)
        values = fruit_physics_of(tree, fruit, physics)
        if not physics.detachable:
            base = f"{result.link_paths[link]}/fruits"
            UsdGeom.Scope.Define(stage, base)
            centre_local = (centre - mid) @ R
            attach_local = (attach - mid) @ R
            sphere = _author_fruit(stage, f"{base}/fruit_{fruit}", centre_local, r, fruit_mat)
            _author_stem(stage, f"{base}/stem_{fruit}", attach_local, centre_local, r, appearance.stem_radius_m, stem_mat)
            prim = sphere.GetPrim()
            if apple_asset:
                _author_apple(stage, sphere, tree, fruit, assets, centre, R)
        else:
            path = f"{root_path}/fruits/fruit_{fruit}"
            sphere = _author_fruit(stage, path, centre, r, fruit_mat)
            prim = sphere.GetPrim()
            if apple_asset:
                _author_apple(stage, sphere, tree, fruit, assets, centre, np.eye(3))
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(float(mass))
            UsdPhysics.CollisionAPI.Apply(prim)
            apply_named_api(prim, "PhysxRigidBodyAPI")
            set_attr(prim, "physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float, solver.linear_damping)
            set_attr(prim, "physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float, solver.angular_damping)
            set_attr(prim, "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float, 0.0)
            apply_named_api(prim, "PhysxCollisionAPI")
            set_attr(prim, "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, solver.contact_offset_m)
            set_attr(prim, "physxCollision:restOffset", Sdf.ValueTypeNames.Float, solver.rest_offset_m)
            stem_path = f"{root_path}/joints/fruits/S_{fruit}"
            _author_stem_joint(stage, stem_path, result.link_paths[link], path, q, mid, attach, centre, values, mass)
            set_attr(prim, "orchard:stemJoint", Sdf.ValueTypeNames.String, stem_path, custom=True)
            detachable_prims.append((prim, centre, r))
        apply_semantics(prim, "apple")
        set_attr(prim, "orchard:organ", Sdf.ValueTypeNames.String, "fruit", custom=True)
        set_attr(prim, "orchard:organId", Sdf.ValueTypeNames.Int, int(fruit), custom=True)
        set_attr(prim, "orchard:fruitRadius", Sdf.ValueTypeNames.Float, float(r), custom=True)
        set_attr(prim, "orchard:fruitMass", Sdf.ValueTypeNames.Float, float(mass), custom=True)
        set_attr(prim, "orchard:attachLink", Sdf.ValueTypeNames.String, result.link_paths[link], custom=True)
        set_attr(prim, "orchard:attachLocal", Sdf.ValueTypeNames.Float3,
                  Gf.Vec3f(*[float(c) for c in ((attach - mid) @ R)]), custom=True)
        set_attr(prim, "orchard:stemLength", Sdf.ValueTypeNames.Float,
                  float(np.linalg.norm(attach - centre)), custom=True)
    for link, area in fruit_area.items():
        prim = stage.GetPrimAtPath(result.link_paths[link])
        set_attr(prim, "orchard:fruitArea", Sdf.ValueTypeNames.Float, float(area), custom=True)
    if detachable_prims:
        _filter_rest_overlaps(stage, result, detachable_prims, physics, material.min_collision_radius_m)
    return {"count": len(loads.fruits), "attached": attached, "detachable": physics.detachable,
            "mass_kg": round(sum(fruit_mass(tree, f, physics) for f in loads.fruits), 4),
            "retention_force_n": physics.stem_break_force_n if physics.detachable else None,
            "break_hold_s": physics.stem_break_hold_s if physics.detachable else None,
            "snap_force_n": (physics.stem_break_force_n * physics.stem_snap_force_ratio
                             if physics.detachable and physics.stem_snap_force_ratio > 0 else None),
            "asset": str(apple_asset) if apple_asset else None}


def _author_fruit(stage, path, centre, radius, material):
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(float(radius))
    xf = UsdGeom.Xformable(sphere)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(c) for c in centre]))
    e = float(radius)
    sphere.CreateExtentAttr([Gf.Vec3f(-e, -e, -e), Gf.Vec3f(e, e, e)])
    UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)
    return sphere


def _author_apple(stage, sphere, tree: Tree, fruit, assets: OrganAssets, origin, frame_rotation):
    """The apple asset under the collider sphere (whose prim sits at ``origin`` in a frame rotated by
    ``frame_rotation``), placed as in ``tree.usd``. The sphere becomes a render guide."""
    t, R, scale = apple_placement(tree, fruit, assets)
    t_local, R_local = to_frame(origin, frame_rotation, t, R)
    prim = reference_asset(stage, f"{sphere.GetPath()}/apple", assets.apple, t_local, R_local, scale)
    set_attr(prim, "orchard:organ", Sdf.ValueTypeNames.String, "fruit", custom=True)
    # Purpose inherits, so the apple under the guide states its own (``render``) to stay visible.
    UsdGeom.Imageable(sphere).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdGeom.Imageable(prim).CreatePurposeAttr().Set(UsdGeom.Tokens.render)
    return prim


def _author_stem(stage, path, attach_local, centre_local, radius, stem_radius, material):
    """Thin cylinder from the branch axis to the apple top (link frame)."""
    top = centre_local + (attach_local - centre_local) / max(np.linalg.norm(attach_local - centre_local), 1e-9) * radius
    vec = attach_local - top
    length = float(np.linalg.norm(vec))
    if length < 1e-4:
        return None
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr("X")
    cyl.CreateRadiusAttr(float(stem_radius))
    cyl.CreateHeightAttr(length)
    xf = UsdGeom.Xformable(cyl)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(c) for c in (0.5 * (top + attach_local))]))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rest_frame_quat(vec / length))
    h, rr = 0.5 * length, float(stem_radius)
    cyl.CreateExtentAttr([Gf.Vec3f(-h, -rr, -rr), Gf.Vec3f(h, rr, rr)])
    UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(material)
    return cyl


def _author_stem_joint(stage, path, link_path, fruit_path, q_link, mid, attach, centre, values: dict, mass):
    """Spherical D6 stem: translations locked, weak rotational spring, breakable."""
    joint = UsdPhysics.Joint.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(link_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(fruit_path)])
    q_inv = q_link.GetInverse()
    local0 = rotate(q_inv, np.asarray(attach, dtype=float) - np.asarray(mid, dtype=float))
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(c) for c in local0]))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(q_inv.GetNormalized()))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*[float(c) for c in (np.asarray(attach) - np.asarray(centre))]))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateCollisionEnabledAttr().Set(False)
    # Two ways to detach: the driver releases the stem when the force on it stays above the retention force for
    # ``break_hold_s`` (``orchard:retentionForce``, ``orchard:breakHoldS``), and PhysX's one-step breakForce is
    # ``snap_force_ratio`` times the retention force (0 = no native breaking).
    snap = float(values["break_force_n"]) * float(values["snap_force_ratio"])
    joint.CreateBreakForceAttr().Set(snap if snap > 0 else float("inf"))
    set_attr(joint.GetPrim(), "orchard:retentionForce", Sdf.ValueTypeNames.Float, float(values["break_force_n"]), custom=True)
    set_attr(joint.GetPrim(), "orchard:breakHoldS", Sdf.ValueTypeNames.Float, float(values["break_hold_s"]), custom=True)
    # The apple sits under the articulation root prim: without this flag omni.physx makes it an articulation
    # link, whose joint cannot break. Excluded, it is a rigid body on a D6 joint that can break and be disabled.
    joint.CreateExcludeFromArticulationAttr().Set(True)
    jprim = joint.GetPrim()
    for axis in ("transX", "transY", "transZ"):
        lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
        lim.CreateLowAttr().Set(1.0)
        lim.CreateHighAttr().Set(-1.0)
    kp = values["stiffness_nm_per_rad"] * math.pi / 180.0
    kd = values["damping_nm_s_per_rad"] * math.pi / 180.0
    for axis in ("rotX", "rotY", "rotZ"):
        lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
        lim.CreateLowAttr().Set(-170.0)
        lim.CreateHighAttr().Set(170.0)
        drive = UsdPhysics.DriveAPI.Apply(jprim, axis)
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(float(kp))
        drive.CreateDampingAttr().Set(float(kd))
        drive.CreateTargetPositionAttr().Set(0.0)
    set_attr(jprim, "orchard:fruitMass", Sdf.ValueTypeNames.Float, float(mass), custom=True)
    return joint


def _filter_rest_overlaps(stage, result, apples, physics, min_radius: float = 0.0):
    """Filter apple-apple and apple-capsule pairs that overlap at rest (``min_radius`` = collider floor)."""
    segs = result.segments
    a = np.array([s.p0 for s in segs], dtype=float)
    b = np.array([s.p1 for s in segs], dtype=float)
    r_cap = np.maximum(np.array([s.radius for s in segs], dtype=float), min_radius)
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    margin = physics.rest_overlap_margin_m
    for i, (prim, centre, r) in enumerate(apples):
        targets = []
        ap = centre[None, :] - a
        t = np.clip(np.einsum("ij,ij->i", ap, ab) / ab2, 0.0, 1.0)
        d = np.linalg.norm(centre[None, :] - (a + t[:, None] * ab), axis=1) - r_cap
        for k in np.where(d < r + margin)[0]:
            targets.append(Sdf.Path(result.link_paths[int(k)]))
        for prim2, centre2, r2 in apples[i + 1:]:
            if np.linalg.norm(centre2 - centre) < r + r2 + margin:
                targets.append(prim2.GetPath())
        if targets:
            UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(targets)
