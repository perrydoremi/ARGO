"""Compose articulated trees into one ``scene.usd`` (pxr only, no Isaac).

    python ltreesim/tools/build_articulated_scene.py \\
        --variants outputs/ltreesim/<cohort_id> --rows 2 --per-row 5 \\
        --in-row-spacing 0.5 --row-spacing 3.0 --out results/orchard/scene.usd

Each tree is referenced from its ``tree_articulated.usd`` under a placed Xform in ``/World/Trees``. The scene adds a
physics scene, a ground collider drawn with a metre grid, lights and a camera, so it opens in Isaac Sim. Options add a
trellis of posts and wires, a bark material, a textured ground and an HDRI sky.

Writes the scene file and, for the grid ground, ``ground_grid.png`` beside it.
"""

from __future__ import annotations

import argparse
import random
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402

from ltreesim.tree_physics import build_simple_ground, configure_physics_scene  # noqa: E402
from ltreesim.tree_visuals import apply_semantics  # noqa: E402

ARTICULATED = "tree_articulated.usd"
GRID_TEXTURE = "ground_grid.png"
#: Colour of the grid ground (sRGB, 0-1) and the factors that darken its 10 cm lines and its metre lines.
GROUND_COLOR = (0.78, 0.84, 0.74)
GRID_MINOR, GRID_MAJOR = 0.955, 0.86


def write_grid_texture(path: Path, color=GROUND_COLOR, px: int = 512) -> Path:
    """A square RGB PNG of one grid metre: the ground colour, a faint line every 10 cm and a dark line on the metre.
    It is written without PIL."""
    shade = np.ones((px, px))
    for k in range(1, 10):
        c = k * px // 10
        shade[c - 1:c + 1, :] = GRID_MINOR
        shade[:, c - 1:c + 1] = GRID_MINOR
    shade[:3, :] = shade[-3:, :] = GRID_MAJOR   # the metre line straddles the tile edge
    shade[:, :3] = shade[:, -3:] = GRID_MAJOR
    rgb = (shade[:, :, None] * np.array(color, dtype=float) * 255).round().astype(np.uint8)
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(px))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", px, px, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return path


def build_grid_ground(stage, size: float, out_dir: Path, color=GROUND_COLOR):
    """The flat box collider (hidden) under a visual plane textured with the metre grid in ``color``."""
    collider = build_simple_ground(stage, "/World/Ground", size=size)
    UsdGeom.Imageable(collider).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    write_grid_texture(out_dir / GRID_TEXTURE, color)
    half = size / 2.0
    # Tessellated into cells: RTX shades one huge polygon unevenly with distance.
    n = max(int(round(size / 2.0)), 1)
    axis = np.linspace(-half, half, n + 1)
    gx, gy = np.meshgrid(axis, axis, indexing="xy")
    points = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.002)], axis=1)
    i = np.arange(n)[:, None] * (n + 1) + np.arange(n)[None, :]
    faces = np.stack([i, i + 1, i + n + 2, i + n + 1], axis=2).reshape(-1, 4)
    plane = UsdGeom.Mesh.Define(stage, "/World/GroundPlane")
    plane.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    plane.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(faces)))
    plane.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    plane.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * len(points)))
    plane.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    plane.CreateExtentAttr([Gf.Vec3f(-half, -half, 0.0), Gf.Vec3f(half, half, 0.01)])
    st = UsdGeom.PrimvarsAPI(plane).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy((points[:, :2] + half).astype(np.float32)))   # one tile per metre
    material = UsdShade.Material.Define(stage, "/World/Looks/Grid")
    reader = UsdShade.Shader.Define(stage, "/World/Looks/Grid/StReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, "/World/Looks/Grid/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{GRID_TEXTURE}")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    shader = UsdShade.Shader.Define(stage, "/World/Looks/Grid/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    # Fully matte: a specular ground darkens toward the horizon under RTX's grazing-angle reflections.
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(material)
    return plane


def _find_texture(tex_dir: Path, *keys):
    """First image in ``tex_dir`` whose name contains one of ``keys`` (PolyHaven naming)."""
    for key in keys:
        for path in sorted(tex_dir.iterdir()):
            if key in path.name.lower() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".exr"):
                return path
    return None


def _resolve_texture_paths(stage, root_path: str, tex_dir: Path) -> int:
    """Point every asset path under ``root_path`` at ``tex_dir``'s file of the same name and return the count."""
    fixed = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attr.Get()
            if not value or not getattr(value, "path", None):
                continue
            candidate = tex_dir / Path(value.path).name
            if candidate.exists():
                attr.Set(Sdf.AssetPath(str(candidate.resolve())))
                fixed += 1
    return fixed


def _omnipbr_material(stage, material_path: str, inputs: dict):
    """An OmniPBR (MDL) material with the shader ``inputs``, name -> (type, value)."""
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset("OmniPBR.mdl", "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    for name, (type_name, value) in inputs.items():
        shader.CreateInput(name, type_name).Set(value)
    return material


def bark_material(stage, tex_dir: Path, tiles_per_metre: float):
    """PBR bark from a PolyHaven texture set, projected onto the wood in object space (no UVs needed)."""
    diff = _find_texture(tex_dir, "_diff", "albedo", "_col")
    nor = _find_texture(tex_dir, "nor_gl", "normal")
    rough = _find_texture(tex_dir, "_rough")
    ao = _find_texture(tex_dir, "_ao")
    if diff is None:
        raise SystemExit(f"no diffuse texture found in {tex_dir}")
    inputs = {
        "diffuse_texture": (Sdf.ValueTypeNames.Asset, str(diff.resolve())),
        "project_uvw": (Sdf.ValueTypeNames.Bool, True),
        "world_or_object": (Sdf.ValueTypeNames.Bool, False),
        "texture_scale": (Sdf.ValueTypeNames.Float2,
                          Gf.Vec2f(float(tiles_per_metre), float(tiles_per_metre))),
    }
    if nor is not None:
        inputs["normalmap_texture"] = (Sdf.ValueTypeNames.Asset, str(nor.resolve()))
    if rough is not None:
        inputs["reflectionroughness_texture"] = (Sdf.ValueTypeNames.Asset, str(rough.resolve()))
        inputs["reflection_roughness_texture_influence"] = (Sdf.ValueTypeNames.Float, 1.0)
    if ao is not None:
        inputs["ao_texture"] = (Sdf.ValueTypeNames.Asset, str(ao.resolve()))
    return _omnipbr_material(stage, "/World/Looks/Bark", inputs)


def collect_variants(root: Path, needed: int) -> list:
    """The first ``needed`` variant dirs under a cohort (or the one variant dir) that carry a ``tree_articulated.usd``,
    in seed order."""
    candidates = []
    for path in [root] if (root / ARTICULATED).is_file() else sorted(
        root.glob("lt_*"), key=lambda p: int(p.name.split("_")[1])
    ):
        if (path / ARTICULATED).is_file():
            candidates.append(path)
    if len(candidates) < needed:
        raise SystemExit(
            f"need {needed} variants with {ARTICULATED} under {root}, "
            f"found {len(candidates)} -- generate them with "
            f'"articulated": true and a large enough count'
        )
    return candidates[:needed]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", required=True,
                    help="cohort dir (uses its lt_* variants) or one variant dir")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--per-row", type=int, default=5)
    ap.add_argument("--in-row-spacing", type=float, default=0.5,
                    help="tree-to-tree distance along a row [m]")
    ap.add_argument("--row-spacing", type=float, default=3.0,
                    help="row-to-row distance [m]")
    ap.add_argument("--yaw-jitter", type=float, default=0.0,
                    help="random yaw range [deg]; 0 keeps every tree unrotated")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--physics-hz", type=int, default=240)
    ap.add_argument("--ground-size", type=float, default=120.0,
                    help="side of the ground [m]; large, so its edge sits far behind the trees")
    ap.add_argument("--ground-color", type=float, nargs=3, default=GROUND_COLOR, metavar=("R", "G", "B"),
                    help="ground colour of the metre grid, sRGB 0-1")
    ap.add_argument("--plain-ground", action="store_true",
                    help="the bare ground box without the metre grid")
    ap.add_argument("--cam-pos", type=float, nargs=3, default=None,
                    metavar=("X", "Y", "Z"),
                    help="camera position [m]; default keeps the auto frontal view")
    ap.add_argument("--cam-target", type=float, nargs=3, default=(0.0, 0.0, 1.8),
                    metavar=("X", "Y", "Z"),
                    help="look-at point [m] (used with --cam-pos)")
    ap.add_argument("--sky", default=None,
                    help="HDRI file for the dome light (replaces the plain dome + sun)")
    ap.add_argument("--sky-intensity", type=float, default=1000.0)
    ap.add_argument("--ground-usd", default=None,
                    help="textured ground USD to reference instead of the flat box "
                         "(its meshes get colliders)")
    ap.add_argument("--ground-textures", default=None,
                    help="directory holding the ground USD's texture files (paths are re-pointed)")
    ap.add_argument("--bark-textures", default=None,
                    help="PBR bark texture dir (PolyHaven naming); projected in object space onto every wood piece")
    ap.add_argument("--bark-scale", type=float, default=3.0,
                    help="bark texture tiles per metre (triplanar)")
    ap.add_argument("--trellis", default=None,
                    help="pole USD to reference; adds a post-and-wire trellis along each row")
    ap.add_argument("--post-spacing", type=float, default=6.0, help="post-to-post distance [m]")
    ap.add_argument("--post-margin", type=float, default=3.0,
                    help="posts extend this far beyond the end tree trunks [m] (must clear the canopies)")
    ap.add_argument("--wire-heights", type=float, nargs="+", default=[0.7, 1.3, 1.9, 2.45],
                    help="trellis wire heights [m]")
    ap.add_argument("--wire-radius", type=float, default=0.0025)
    ap.add_argument("--focal", type=float, default=24.0,
                    help="camera focal length [mm]")
    ap.add_argument("--out", default="scene.usd")
    args = ap.parse_args()

    root = Path(args.variants).resolve()
    count = args.rows * args.per_row
    variants = collect_variants(root, count)
    rng = random.Random(args.seed)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    configure_physics_scene(stage, "/World/physicsScene", hz=args.physics_hz)
    if args.ground_usd:
        ground = stage.DefinePrim("/World/Ground", "Xform")
        ground.GetReferences().AddReference(str(Path(args.ground_usd).resolve()))
        if args.ground_textures:
            fixed = _resolve_texture_paths(stage, "/World/Ground", Path(args.ground_textures))
            print(f"ground: re-pointed {fixed} texture path(s)")
        for prim in Usd.PrimRange(ground):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
    elif args.plain_ground:
        build_simple_ground(stage, "/World/Ground", size=args.ground_size)
    else:
        build_grid_ground(stage, args.ground_size, out_path.parent, tuple(args.ground_color))

    if args.sky:
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
        dome.CreateTextureFileAttr().Set(str(Path(args.sky).resolve()))
        dome.CreateIntensityAttr(float(args.sky_intensity))
    else:
        # Studio light: a bright dome for soft fill and a mild sun for gentle, not black, shadows.
        dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
        dome.CreateIntensityAttr(650.0)
        sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
        sun.CreateIntensityAttr(900.0)
        sun.CreateAngleAttr(2.0)
        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 0.0, 40.0))

    UsdGeom.Scope.Define(stage, "/World/Trees")
    span_x = (args.per_row - 1) * args.in_row_spacing
    span_y = (args.rows - 1) * args.row_spacing
    placed = []
    for r in range(args.rows):
        for i in range(args.per_row):
            variant = variants[r * args.per_row + i]
            name = f"tree_r{r}_{i:02d}"
            prim = stage.DefinePrim(f"/World/Trees/{name}", "Xform")
            prim.GetReferences().AddReference(str(variant / ARTICULATED))
            x = i * args.in_row_spacing - span_x / 2.0
            y = r * args.row_spacing - span_y / 2.0
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
            t_op = ops.get(UsdGeom.XformOp.TypeTranslate) or xf.AddTranslateOp()
            t_op.Set(Gf.Vec3d(x, y, 0.0))
            if args.yaw_jitter:
                yaw = rng.uniform(-args.yaw_jitter, args.yaw_jitter)
                (ops.get(UsdGeom.XformOp.TypeRotateZ) or xf.AddRotateZOp()).Set(yaw)
            prim.CreateAttribute("orchard:sourceVariant", Sdf.ValueTypeNames.String,
                                 custom=True).Set(variant.name)
            placed.append((name, variant.name, x, y))

    if args.trellis:
        pole_usd = str(Path(args.trellis).resolve())
        UsdGeom.Scope.Define(stage, "/World/Trellis")
        half_x = span_x / 2.0 + args.post_margin
        n_posts = max(2, int(round(2.0 * half_x / args.post_spacing)) + 1)
        xs = [-half_x + i * (2.0 * half_x) / (n_posts - 1) for i in range(n_posts)]
        wires = 0
        for r in range(args.rows):
            y = r * args.row_spacing - span_y / 2.0
            for i, x in enumerate(xs):
                post = stage.DefinePrim(f"/World/Trellis/post_r{r}_{i:02d}", "Xform")
                post.GetReferences().AddReference(pole_usd)
                pxf = UsdGeom.Xformable(post)
                pxf.ClearXformOpOrder()
                pxf.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
                for prim in Usd.PrimRange(post):
                    if prim.IsA(UsdGeom.Mesh):
                        UsdPhysics.CollisionAPI.Apply(prim)
                apply_semantics(post, "pole")
            for h in args.wire_heights:
                wire = UsdGeom.Cylinder.Define(stage, f"/World/Trellis/wire_r{r}_{wires:02d}")
                wire.CreateAxisAttr("X")
                wire.CreateRadiusAttr(float(args.wire_radius))
                wire.CreateHeightAttr(2.0 * half_x)
                wire.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.35, 0.35)])
                wr = float(args.wire_radius)
                wire.CreateExtentAttr([Gf.Vec3f(-half_x, -wr, -wr), Gf.Vec3f(half_x, wr, wr)])
                wxf = UsdGeom.Xformable(wire)
                wxf.ClearXformOpOrder()
                wxf.AddTranslateOp().Set(Gf.Vec3d(0.0, y, float(h)))
                # No collider: the wires thread through the canopies and would overlap branches and apples at rest.
                apply_semantics(wire.GetPrim(), "wire")
                wires += 1
        print(f"trellis: {n_posts * args.rows} post(s), {wires} wire(s)")

    if args.bark_textures:
        bark = bark_material(stage, Path(args.bark_textures), args.bark_scale)
        bound = 0
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Trees")):
            if prim.GetName() == "wood" and prim.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(bark)
                bound += 1
        trellis_root = stage.GetPrimAtPath("/World/Trellis")
        if trellis_root:
            # Trellis posts get the same wood look.
            for prim in Usd.PrimRange(trellis_root):
                if prim.IsA(UsdGeom.Mesh):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(bark)
                    bound += 1
        print(f"bark: bound to {bound} wood piece(s)")

    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    cam.CreateFocalLengthAttr(args.focal)
    cxf = UsdGeom.Xformable(cam.GetPrim())
    if args.cam_pos is not None:
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*args.cam_pos),
                                       Gf.Vec3d(*args.cam_target),
                                       Gf.Vec3d(0.0, 0.0, 1.0))
        cxf.AddTransformOp().Set(view.GetInverse())
    else:
        dist = 2.2 * max(span_x, span_y, 4.0)
        cxf.AddTranslateOp().Set(Gf.Vec3d(0.0, -dist, 2.0))
        cxf.AddRotateXOp().Set(82.0)

    stage.GetRootLayer().Save()
    print(f"wrote {out_path}")
    print(f"{len(placed)} trees: {args.rows} row(s) x {args.per_row}, "
          f"{args.in_row_spacing} m in-row, {args.row_spacing} m between rows")
    for name, variant, x, y in placed:
        print(f"  {name:<12} {variant:<8} at ({x:+.2f}, {y:+.2f})")


if __name__ == "__main__":
    main()
