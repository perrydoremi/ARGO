"""Organ assets: USD files referenced once per flower and per fruit in place of the procedural petals and spheres.

An asset is any USD file with a default prim, Z up and in metres. An apple has its stem at the top and a flower has
its head above the origin. The ``tree.usd`` / ``tree_articulated.usd`` writers place the apple's top at the
receptacle and scale it to the fruit's diameter. They place the flower's head base at the receptacle and scale it to
``flower_width_m``, or to ``flower_bud_scale`` of it while the cluster is in bud. The reference is written with a
path relative to the layer so a variant directory can move with its assets. The prims are ``instanceable`` so a tree
with hundreds of apples uploads one apple. ``asset_frame`` measures each asset once (``AssetFrame``). The module
needs only the standard library, numpy and pxr.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

from .params import Overrides
from .usd import matrix_to_quat, quat_to_matrix


@dataclass
class OrganAssets(Overrides):
    """The ``assets`` block of a request or of ``growth.jsonc``: which USD files draw the apples and the flowers
    (None = the procedural sphere / petals)."""

    apple: str | None = None        # USD file, Z up, with the stem at the top. Scaled to each fruit's diameter.
    flower: str | None = None       # USD file, Z up, with the head above the origin. Scaled to flower_width_m when open.
    flower_width_m: float = 0.04    # an open apple flower is 3-5 cm across
    flower_bud_scale: float = 0.45  # the closed cluster (until bud_break + 0.6) is drawn this much smaller
    bark: str | None = None         # a seamless sRGB image wrapped around every trunk and branch (width around, height along)
    bark_tile_m: float = 0.25       # the image's width in metres around the branch. Its height follows the aspect ratio.

    def validate(self) -> None:
        if not (0.0 < float(self.flower_width_m) < 0.5):
            raise ValueError("flower_width_m must be within (0, 0.5) m")
        if not (0.0 < float(self.flower_bud_scale) <= 1.0):
            raise ValueError("flower_bud_scale must be within (0, 1]")
        if not (0.0 < float(self.bark_tile_m) < 5.0):
            raise ValueError("bark_tile_m must be within (0, 5) m")
        for name in ("apple", "flower", "bark"):
            path = getattr(self, name)
            if path is not None and not Path(path).expanduser().is_file():
                raise ValueError(f"assets.{name}: no such file {path!r}")

    @classmethod
    def from_settings(cls, block: dict | None, base_dir, apple=None, flower=None, bark=None) -> "OrganAssets":
        """Build from the ``assets`` block of a settings file. Relative paths are taken from ``base_dir`` (the file's
        directory). ``apple`` / ``flower`` / ``bark`` override the block and are relative to the working directory.
        Null entries mean procedural. The result is validated once everything is resolved."""
        values = {k: v for k, v in dict(block or {}).items() if k not in ("apple", "flower", "bark") or v}
        for name, override in (("apple", apple), ("flower", flower), ("bark", bark)):
            if override:
                values[name] = str(Path(override).expanduser().resolve())
            elif values.get(name) is not None:
                p = Path(values[name]).expanduser()
                values[name] = str(p if p.is_absolute() else (Path(base_dir) / p).resolve())
        return cls.from_dict(values)

    @property
    def any(self) -> bool:
        return self.apple is not None or self.flower is not None or self.bark is not None

    def bark_tile(self) -> tuple[float, float]:
        """(width, height) in metres of one repeat of the bark image: ``bark_tile_m`` around, the aspect ratio along."""
        w = float(self.bark_tile_m)
        return w, w * image_aspect(self.bark)


@dataclass
class AssetFrame:
    """Where an asset's geometry sits in its own coordinates: the centre of its footprint at its lowest and highest
    point, and its size."""

    bottom: np.ndarray
    top: np.ndarray
    width: float
    height: float


_FRAMES: dict = {}


def asset_frame(path) -> AssetFrame:
    """Measure the asset at its start time code (what a viewer shows at time 0), skinning meshes under a skeleton."""
    path = str(Path(path).expanduser().resolve())
    if path in _FRAMES:
        return _FRAMES[path]
    stage = Usd.Stage.Open(path)
    if stage is None:
        raise FileNotFoundError(path)
    time = Usd.TimeCode(stage.GetStartTimeCode()) if stage.HasAuthoredTimeCodeRange() else Usd.TimeCode.Default()
    xf_cache = UsdGeom.XformCache(time)
    skel_cache = UsdSkel.Cache()
    for prim in stage.Traverse():
        if prim.IsA(UsdSkel.Root):
            skel_cache.Populate(UsdSkel.Root(prim), Usd.PrimDefaultPredicate)
    points = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not UsdGeom.Imageable(prim).ComputeVisibility(time) == UsdGeom.Tokens.inherited:
            continue
        pts = UsdGeom.Mesh(prim).GetPointsAttr().Get(time)
        if not pts:
            continue
        pts = Vt.Vec3fArray(pts)
        query = skel_cache.GetSkinningQuery(prim)
        skinned = False
        if query:
            skel_query = skel_cache.GetSkelQuery(UsdSkel.BindingAPI(prim).GetSkeleton())
            if skel_query:
                xforms = skel_query.ComputeSkinningTransforms(time)
                if xforms and query.ComputeSkinnedPoints(xforms, pts, time):
                    m = np.array(xf_cache.GetLocalToWorldTransform(skel_query.GetPrim()), dtype=float)
                    skinned = True
        if not skinned:
            m = np.array(xf_cache.GetLocalToWorldTransform(prim), dtype=float)
        p = np.asarray(pts, dtype=float)
        points.append(p @ m[:3, :3] + m[3, :3])
    if not points:
        raise ValueError(f"{path}: no visible mesh")
    p = np.concatenate(points)
    lo, hi = p.min(axis=0), p.max(axis=0)
    centre = 0.5 * (lo[:2] + hi[:2])
    frame = AssetFrame(bottom=np.array([centre[0], centre[1], lo[2]]), top=np.array([centre[0], centre[1], hi[2]]),
                       width=float(max(hi[0] - lo[0], hi[1] - lo[1])), height=float(hi[2] - lo[2]))
    _FRAMES[path] = frame
    return frame


def axis_rotation(axis, roll: float = 0.0) -> np.ndarray:
    """Rotation (columns = rotated axes) taking +Z onto ``axis`` with a ``roll`` (rad) about it. +X and +Y end up
    perpendicular to the axis."""
    z = np.asarray(axis, dtype=float)
    z = z / max(np.linalg.norm(z), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(roll), np.sin(roll)
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=1)


def organ_roll(oid, salt: int = 0) -> float:
    """A fixed random roll (rad) per organ id so no two referenced assets face the same way."""
    return float(np.random.default_rng([int(oid), 0xA55E7 + int(salt)]).uniform(0.0, 2.0 * np.pi))


_ASPECTS: dict = {}


def image_aspect(path) -> float:
    """height / width of an image file, read from its PNG or JPEG header (1.0 when unknown)."""
    path = str(Path(path).expanduser().resolve())
    if path in _ASPECTS:
        return _ASPECTS[path]
    w = h = None
    with open(path, "rb") as f:
        head = f.read(32)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        elif head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                marker = f.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    break
                size = int.from_bytes(f.read(2), "big")
                if marker[1] in (0xC0, 0xC1, 0xC2):
                    f.read(1)
                    h, w = int.from_bytes(f.read(2), "big"), int.from_bytes(f.read(2), "big")
                    break
                f.seek(size - 2, 1)
    _ASPECTS[path] = (h / w) if w and h else 1.0
    return _ASPECTS[path]


def relative_asset_path(asset_path, layer) -> str:
    """The asset's path as the layer should reference it: anchored relative (``./`` / ``../``) when both are files
    on disk, else absolute."""
    asset = Path(asset_path).expanduser().resolve()
    layer_path = layer.realPath if hasattr(layer, "realPath") else str(layer)
    if not layer_path:
        return str(asset)
    try:
        rel = os.path.relpath(asset, Path(layer_path).resolve().parent)
    except ValueError:
        return str(asset)
    return rel if rel.startswith(".") else f"./{rel}"


def reference_asset(stage, prim_path: str, asset_path, translate, rotation: np.ndarray, scale: float,
                    instanceable: bool = True) -> Usd.Prim:
    """An ``Xform`` at ``prim_path`` referencing ``asset_path``'s default prim, placed by ``translate`` (world),
    ``rotation`` (columns = the asset's axes in the world) and a uniform ``scale``."""
    xform = UsdGeom.Xform.Define(stage, prim_path)
    prim = xform.GetPrim()
    prim.GetReferences().ClearReferences()
    prim.GetReferences().AddReference(relative_asset_path(asset_path, stage.GetRootLayer()))
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*[float(c) for c in translate]))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(matrix_to_quat(rotation))
    xform.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))
    prim.SetInstanceable(bool(instanceable))
    return prim


def referenced_instances(parent: Usd.Prim) -> list:
    """``(name, absolute asset path, translate, rotation, scale)`` of every child of ``parent`` that references an
    asset (as ``reference_asset`` writes them)."""
    layer = parent.GetStage().GetRootLayer()
    out = []
    for child in parent.GetChildren():
        refs = child.GetMetadata("references")
        if not refs:
            continue
        items = list(refs.prependedItems) + list(refs.explicitItems) + list(refs.appendedItems)
        if not items:
            continue
        asset = layer.ComputeAbsolutePath(items[0].assetPath)
        t = np.zeros(3)
        R = np.eye(3)
        s = 1.0
        for op in UsdGeom.Xformable(child).GetOrderedXformOps():
            kind = op.GetOpType()
            if kind == UsdGeom.XformOp.TypeTranslate:
                t = np.array(op.Get(), dtype=float)
            elif kind == UsdGeom.XformOp.TypeOrient:
                q = op.Get()
                R = quat_to_matrix(Gf.Quatd(float(q.GetReal()), Gf.Vec3d(*[float(c) for c in q.GetImaginary()])))
            elif kind == UsdGeom.XformOp.TypeScale:
                s = float(op.Get()[0])
        out.append((child.GetName(), asset, t, R, s))
    return out


def to_frame(frame_origin, frame_rotation, translate, rotation):
    """A world placement (``translate``, ``rotation``) expressed in a parent frame (``origin``, ``R``): ``R^T (t - o)``, ``R^T rot``."""
    P = np.asarray(frame_rotation, dtype=float)
    return P.T @ (np.asarray(translate, dtype=float) - np.asarray(frame_origin, dtype=float)), P.T @ np.asarray(rotation, dtype=float)
