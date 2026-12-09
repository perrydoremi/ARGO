"""Flowers for rendering: the pedicels and petals of the flower organs.

A flower organ is a pedicel with the receptacle at its tip (``ltreesim/docs/TREE_FORMAT.md``). It is drawn as a thin
pedicel with five petals at the receptacle. The petals are closed and pink in bud, open and white at bloom, and gone
from petal fall on (bloom + ``PETAL_FALL_AT``). From then on a flower that set a fruit stays as a bare pedicel. The
mesh goes into ``tree.usd`` as ``/tree/flowers`` and onto the physics asset as per-link pieces. With a flower asset
(``ltreesim.assets``) the petals of each flower are a reference to that asset.
"""

from __future__ import annotations

import math

import numpy as np
from pxr import Sdf, Usd, UsdGeom

from .assets import OrganAssets, asset_frame, axis_rotation, organ_roll, reference_asset
from .tree import STEPS_PER_SEASON, Tree
from .usd import author_mesh, set_attr


def _petal_fall_at() -> float:
    from .calendar import DEFAULT_SEASON_DAYS, Calendar
    from .growth import FLOWER_DAYS
    bloom = 2.0
    return Calendar(seasons=1).t(DEFAULT_SEASON_DAYS[2] + FLOWER_DAYS) - bloom

PETALS = 5
PETAL_LENGTH_M = 0.018            # an open apple flower is 3-5 cm across
PETAL_WIDTH_M = 0.013
#: Petal fall as a fraction of the bloom -> harvest interval: ``growth.FLOWER_DAYS`` after bloom on the default
#: calendar (about 0.153). It stays on the default calendar when the growth runs on another one.
PETAL_FALL_AT = _petal_fall_at()
OPEN_DEG = {"bud": 12.0, "open": 65.0}
COLOR = {"bud": (0.93, 0.45, 0.62), "open": (0.98, 0.94, 0.95), "pedicel": (0.36, 0.42, 0.18)}
PEDICEL_SIDES = 5


def flower_stage(t: float | None) -> str:
    """``bud`` (closed, pink), ``open`` (bloom) or ``fallen`` (petals gone) at the time ``t``."""
    if t is None:
        return "open"
    stage = int(t // 1) % STEPS_PER_SEASON
    alpha = float(t) - int(t // 1)
    if stage == 0:
        return "bud"
    if stage == 1:
        return "bud" if alpha < 0.6 else "open"
    if stage == 2:
        return "open" if alpha < PETAL_FALL_AT else "fallen"
    return "fallen"


def _frame(axis: np.ndarray):
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    return axis, u, np.cross(axis, u)


def _pedicel(a, b, r, n=PEDICEL_SIDES):
    axis, u, v = _frame(b - a)
    ring = [r * (math.cos(2 * math.pi * j / n) * u + math.sin(2 * math.pi * j / n) * v) for j in range(n)]
    pts = np.array([a + o for o in ring] + [b + o for o in ring])
    faces = []
    for j in range(n):
        p, q = j, (j + 1) % n
        faces += [[p, q, n + q], [p, n + q, n + p]]
    return pts, np.array(faces, dtype=np.int64)


def _petals(centre, axis, open_deg: float, scale: float = 1.0):
    """Five diamond petals around ``centre``, lifted ``open_deg`` from the axis (0 = closed along it)."""
    axis, u, v = _frame(axis)
    pts, faces = [centre.copy()], []
    L, W = PETAL_LENGTH_M * scale, PETAL_WIDTH_M * scale
    a = math.radians(open_deg)
    for j in range(PETALS):
        th = 2 * math.pi * j / PETALS
        radial = math.cos(th) * u + math.sin(th) * v
        d = math.cos(a) * axis + math.sin(a) * radial          # the petal's midrib direction
        side = np.cross(d, radial)
        side /= max(np.linalg.norm(side), 1e-12)
        mid = centre + d * 0.5 * L
        tip = centre + d * L
        base = len(pts)
        pts += [mid + side * 0.5 * W, tip, mid - side * 0.5 * W]
        faces += [[0, base, base + 1], [0, base + 1, base + 2]]
    return np.array(pts), np.array(faces, dtype=np.int64)


def flower_mesh(tree: Tree, petals: bool = True):
    """One triangle mesh of every present flower (pedicel plus petals by the stage, pedicels alone with
    ``petals=False``): (points, faces, face_colors)."""
    stage = flower_stage(tree.t)
    pts, faces, colors = [], [], []
    off = 0
    for k in tree.of_type("flower"):
        p = tree.pts(k)
        r = tree.r(k)
        a, b = p[0], p[-1]
        if np.linalg.norm(b - a) < 1e-6:
            continue
        P, F = _pedicel(a, b, max(float(r[0]), 0.0008))
        pts.append(P); faces.append(F + off); colors.append(np.tile(COLOR["pedicel"], (len(F), 1))); off += len(P)
        if stage == "fallen" or not petals:
            continue
        scale = 0.6 if stage == "bud" else 1.0
        P, F = _petals(b, b - a, OPEN_DEG[stage], scale)
        pts.append(P); faces.append(F + off); off += len(P)
        colors.append(np.tile(COLOR[stage], (len(F), 1)))
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3))
    return np.concatenate(pts), np.concatenate(faces), np.concatenate(colors)


def flower_placement(tree: Tree, flower, assets: OrganAssets, stage: str | None = None) -> tuple:
    """Where the flower asset goes for ``flower``, as ``(translate, rotation, scale)``. The asset's bottom centre sits
    at the receptacle with its up axis along the pedicel. Its width is ``flower_width_m`` when open and ``flower_bud_scale``
    of that in bud, and its roll is fixed by the organ id."""
    frame = asset_frame(assets.flower)
    stage = stage or flower_stage(tree.t)
    p = tree.pts(flower)
    a, b = p[0], p[-1]
    axis = b - a
    if np.linalg.norm(axis) < 1e-9:
        axis = np.array([0.0, 0.0, 1.0])
    R = axis_rotation(axis, organ_roll(flower, 1))
    width = float(assets.flower_width_m) * (float(assets.flower_bud_scale) if stage == "bud" else 1.0)
    s = width / max(frame.width, 1e-6)
    return b - R @ (s * frame.bottom), R, s


def write_flower_mesh(usd_path, tree: Tree, assets: OrganAssets | None = None) -> int:
    """Author ``/tree/flowers`` of a variant's ``tree.usd``. An existing prim is replaced, and without flowers there is
    none. The prim is the petal mesh, or with ``assets.flower`` an ``Xform`` holding the ``pedicels`` mesh and one
    referenced flower per flower that still has its petals (``flower_<id>``). Returns the meshed face count."""
    stage = Usd.Stage.Open(str(usd_path))
    root = stage.GetDefaultPrim()
    if not root:
        raise RuntimeError(f"{usd_path} has no default prim")
    path = f"{root.GetPath()}/flowers"
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
    if assets is not None and assets.flower is not None:
        points, tris, colors = flower_mesh(tree, petals=False)
        if len(tris):
            scope = UsdGeom.Xform.Define(stage, path)
            set_attr(scope.GetPrim(), "orchard:organ", Sdf.ValueTypeNames.String, "flowers", custom=True)
            set_attr(scope.GetPrim(), "orchard:asset", Sdf.ValueTypeNames.String, str(assets.flower), custom=True)
            author_mesh(stage, f"{path}/pedicels", points, tris, COLOR["pedicel"], face_colors=colors)
            phase = flower_stage(tree.t)
            if phase != "fallen":
                for k in tree.of_type("flower"):
                    t, R, scale = flower_placement(tree, k, assets, phase)
                    prim = reference_asset(stage, f"{path}/flower_{k}", assets.flower, t, R, scale)
                    set_attr(prim, "orchard:organId", Sdf.ValueTypeNames.Int, int(k), custom=True)
        stage.GetRootLayer().Save()
        return int(len(tris))
    points, tris, colors = flower_mesh(tree)
    if len(tris):
        author_mesh(stage, path, points, tris, COLOR["open"], double_sided=True, face_colors=colors)
    stage.GetRootLayer().Save()
    return int(len(tris))
