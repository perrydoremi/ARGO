#!/usr/bin/env python
"""Compose an ARGO layout into ``scene.json`` (``scenesim.models.OrchardScene``) and ``scene.usd``.

    python scenesim/scene_compose.py outputs/o-sunny_row1/scenes/t0_default/layout.json outputs/o-sunny_row1/scenes/t0_default

The stage is the scene of the paper: the trees, the foreground infrastructure (posts and wires), the background and the
appearance. Plants are referenced from the layout's ``trees_root``. ``layout["articulated"]`` references each variant's
``tree_articulated.usd``. ``layout["background"]`` replaces the plain ground, sky and lighting with the measured or
generated ones.
"""
import argparse
import functools
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

from scenesim import assets_catalog, scene_builder  # noqa: E402
from scenesim.models import Dimensions, OrchardScene, Point3D, SceneObject, scene_to_dict  # noqa: E402


def bark_material(layout: dict) -> dict | None:
    """The row's bark from the photographs (``appearance.json`` ``bark``, extracted by the tune stage) as the builder's triplanar
    OmniPBR config. Its albedo, normal and roughness are tiled at the extracted size. The tuned gain is the diffuse tint, the
    tuned roughness is blended half with the map and the tuned specular is used as it is. Returns None before the tune, when
    the builder binds plain wood."""
    bark = (layout.get("foreground") or {}).get("bark")
    if not bark or not bark.get("material", {}).get("files"):
        return None
    files, tile = bark["material"]["files"], float(bark["material"].get("tile_m") or 0.2)
    gain = [float(g) for g in bark.get("gain", [1.0, 1.0, 1.0])]
    return {"textures_dir": str(Path(files["albedo"]).parent), "albedo": Path(files["albedo"]).name, "normal": Path(files["normal"]).name,
            "roughness": Path(files["roughness"]).name, "material_path": "/World/Looks/Bark", "project_uvw": True, "world_or_object": True,
            "texture_scale": [1.0 / tile, 1.0 / tile],
            "shader": {"diffuse_tint": gain, "albedo_desaturation": 0.0, "albedo_brightness": 1.0, "ao_to_diffuse": 0.0, "bump_factor": 0.7,
                       "specular_level": float(bark.get("specular", 0.1)), "reflection_roughness_constant": float(bark.get("roughness", 0.8)),
                       "reflection_roughness_texture_influence": 0.5}}


def make_scene(layout: dict) -> OrchardScene:
    env = assets_catalog.build_env_assets(layout["trees_root"], bark=bark_material(layout))
    env["poles"]["height_m"] = float(layout["post_height_m"])
    env["poles"]["diameter_m"] = float(layout["post_diameter_m"])
    env["plants"]["articulated"] = bool(layout.get("articulated"))
    scene = OrchardScene(id=layout["scene_id"], description=f"apple orchard {layout['row']} reconstructed from a walk-along video",
                         style="dormant",
                         field_size=list(layout["field_size"]), env_assets=env)
    r_w = float(layout["wire_radius_m"])
    counters = {"tree": 0, "pole": 0, "wire": 0}
    for o in layout["objects"]:
        kind = o["kind"]
        counters[kind] += 1
        if kind == "tree":
            scene.objects.append(SceneObject(id=f"tree_{counters['tree']:03d}", type="apple_tree", position=Point3D(o["x"], o["y"], o["z"]),
                                             rotation_z=float(o["yaw"]), dimensions=Dimensions(1.0, 1.0, float(o.get("height_m", 3.0))),
                                             variant=o["variant"], row=int(o["row"]),
                                             description=(f"initial simulated tree {o['tree_index']}" + (" (refined)" if o.get("refined") else "")) if "tree_index" in o else "background"))
        elif kind == "pole":
            dia = float(layout["post_diameter_m"])      # every post the same size
            scene.objects.append(SceneObject(id=f"pole_{counters['pole']:03d}", type="pole", position=Point3D(o["x"], o["y"], o["z"]),
                                             dimensions=Dimensions(dia, dia, layout["post_height_m"]), row=int(o["row"])))
        elif kind == "wire":
            r = float(o.get("radius", r_w))
            scene.objects.append(SceneObject(id=f"wire_{counters['wire']:03d}", type="wire", position=Point3D(o["x"], o["y"], o["z"]), rotation_z=0.0,
                                             dimensions=Dimensions(r * 2, r * 2, r * 2), scale=[r, r, float(o["length"])], row=int(o["row"])))
    scene.metadata = {"crop": "apple", "row_orientation": "x", "trellised": True, "source": "argo", "capture": layout.get("capture"),
                      "rows": [{"offset": r["y"], "start": r["x_start"], "end": r["x_end"], "orientation": "x"} for r in layout["rows"]],
                      "row_spacing_m": layout["row_spacing_m"], "shift": layout["shift"], "n_refined": layout.get("n_refined", 0)}
    return scene


@functools.lru_cache(maxsize=None)
def mean_albedo(texture: str) -> tuple:
    """The mean colour (r, g, b, linear) of an sRGB texture file."""
    img = cv2.imread(texture, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"texture not found: {texture}")
    c = img[..., ::-1].astype(np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in linear.reshape(-1, 3).mean(axis=0))


def textured_material(stage, path: str, albedo: Path, normal: Path, color, roughness: float, specular: float) -> UsdShade.Material:
    """A UsdPreviewSurface of the ``albedo`` texture scaled so that its mean colour is ``color`` (the grain stays), with the
    ``normal`` map. ``roughness`` runs from 0 (mirror) to 1 (matte) and ``specular`` is the reflectance at normal incidence
    (0 to 1)."""
    mat = UsdShade.Material.Define(stage, Sdf.Path(path))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(path + "/Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    uv = UsdShade.Shader.Define(stage, Sdf.Path(path + "/uv"))
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    uv_out = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def texture(name: str, file: Path, space: str, scale, bias) -> UsdShade.Output:
        tex = UsdShade.Shader.Define(stage, Sdf.Path(f"{path}/{name}"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file)))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        return tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

    tint = [float(c) / max(m, 1e-4) for c, m in zip(color, mean_albedo(str(albedo)))]
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture("albedo", albedo, "sRGB", (*tint, 1.0), (0.0, 0.0, 0.0, 0.0)))
    shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture("normal", normal, "raw", (2.0, 2.0, 2.0, 1.0), (-1.0, -1.0, -1.0, 0.0)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    set_specular(shader, specular)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def set_specular(shader: UsdShade.Shader, specular: float) -> None:
    """UsdPreviewSurface has no ``specular`` float. In its metallic workflow the reflectance at normal incidence F0 comes
    from ``ior`` (F0 = ((ior - 1) / (ior + 1))^2), so ``specular`` is written as that ior (0.04 is ior 1.5, glass)."""
    f0 = float(np.clip(specular, 0.0, 0.95))
    r = np.sqrt(f0)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(float((1.0 + r) / max(1.0 - r, 1e-3)))


def tint_posts(stage, layout: dict, mtl: dict, gain: list) -> int:
    """The tuned post material on every pole: the catalogue's post texture tinted to the tuned colour times the gain (its
    mean albedo), with the tuned roughness and specular. The gain is the posts' own when tuned, else the bark's, because
    the posts are wood lit like the trunks."""
    color = [float(c) * float(g) for c, g in zip(mtl.get("color", [0.55, 0.52, 0.48]), gain)]
    textures = Path(assets_catalog.POLE_TEXTURES)
    mat = textured_material(stage, "/World/Looks/TunedPost", textures / assets_catalog.POLE_ALBEDO, textures / assets_catalog.POLE_NORMAL,
                            color, mtl.get("roughness", 0.7), mtl.get("specular", 0.2))
    n_pole, n = 0, 0
    for o in layout["objects"]:
        if o["kind"] != "pole":
            continue
        n_pole += 1
        for prim in _prims_named(stage, f"pole_{n_pole:03d}"):
            for p in Usd.PrimRange(prim):
                if p.GetTypeName() == "Mesh":
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                    n += 1
    return n


def _prims_named(stage, name: str) -> list:
    return [p for p in stage.Traverse() if p.GetName() == name]


def tilt_anchors(stage, layout: dict) -> int:
    """Turn each anchor post onto its measured direction and scale it to its measured length."""
    from pxr import Gf, UsdGeom
    n_pole, n_done = 0, 0
    for o in layout["objects"]:
        if o["kind"] != "pole":
            continue
        n_pole += 1
        if not o.get("direction"):
            continue
        for prim in _prims_named(stage, f"pole_{n_pole:03d}"):
            xf = UsdGeom.Xformable(prim)
            scale = None
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    scale = op.Get()
            d = Gf.Vec3d(*[float(v) for v in o["direction"]]).GetNormalized()
            rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), d)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(float(o["x"]), float(o["y"]), float(o["z"])))
            xf.AddOrientOp().Set(Gf.Quatf(rot.GetQuat()))
            if scale is not None:
                sz = float(scale[2]) * float(o["length"]) / float(layout["post_height_m"])
                sxy = float(scale[0])           # the pole's diameter (every post and anchor the same)
                xf.AddScaleOp().Set(Gf.Vec3f(sxy, sxy, sz))
            n_done += 1
    return n_done


def darken_pipes(stage, layout: dict) -> int:
    """The irrigation line is black polyethylene, not galvanised wire."""
    from pxr import Gf, UsdGeom
    n_wire, n_done = 0, 0
    for o in layout["objects"]:
        if o["kind"] != "wire":
            continue
        n_wire += 1
        if not o.get("pipe"):
            continue
        for prim in _prims_named(stage, f"wire_{n_wire:03d}"):
            for child in prim.GetChildren():
                geom = UsdGeom.Gprim(child)
                if geom:
                    geom.CreateDisplayColorAttr().Set([Gf.Vec3f(0.04, 0.04, 0.04)])
                    n_done += 1
    return n_done



GROUND_MDL = PROJECT_ROOT / "scenesim" / "mdl" / "FieldGround.mdl"


def layer_material(stage, path: str, lay: dict, gain: list, override: dict) -> UsdShade.Material:
    """A ground layer's material: ``FieldGround.mdl`` (a Lambertian base under a plainly weighted glossy layer, so the
    field keeps its colour to the horizon) with the layer's extracted albedo and normal map (``material``). The albedo is
    multiplied by the ground gain and the layer's own gain. Both maps are tiled on the terrain's metric ``st`` at the
    material's size. Specular (the glossy weight) and roughness come from the layer and ``override`` (gain, roughness,
    specular) comes from the tune agent."""
    files = (lay.get("material") or {}).get("files") or {}
    if not all(k in files for k in ("albedo", "normal")):
        raise ValueError(f"ground layer {lay['name']} has no extracted material (albedo, normal): the tune stage extracts the materials; run `tune` first")
    mtl = {**{k: lay.get(k) for k in ("roughness", "specular")}, **override}
    tile = float(lay["material"].get("tile_m", 2.56))
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(str(GROUND_MDL.resolve()), "mdl")
    shader.SetSourceAssetSubIdentifier("FieldGround", "mdl")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    shader.CreateInput("albedo", Sdf.ValueTypeNames.Asset).Set(str(files["albedo"]))
    shader.CreateInput("normal_map", Sdf.ValueTypeNames.Asset).Set(str(files["normal"]))
    own = [float(g) for g in (override.get("gain") or [1.0, 1.0, 1.0])]
    shader.CreateInput("tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(g) * o for g, o in zip(gain, own)]))
    shader.CreateInput("tile", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0 / tile, 1.0 / tile))
    shader.CreateInput("normal_tile", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.0 / tile, 1.0 / tile))
    shader.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(float(np.clip(mtl.get("specular") if mtl.get("specular") is not None else 0.0, 0.0, 1.0)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(np.clip(mtl.get("roughness") if mtl.get("roughness") is not None else 0.8, 0.0, 1.0)))
    shader.CreateInput("bump", Sdf.ValueTypeNames.Float).Set(0.7)
    return mat


def photographed_material(stage, path: str, bg: dict, base: dict, gain: list, override: dict, shift: np.ndarray) -> UsdShade.Material:
    """The ground as photographed: the filled orthophoto (``ground_albedo``, the lifted orthophoto where it was seen, the
    layers' materials elsewhere) laid once over the inner box, with the base layer's normal map tiled under it."""
    mat = layer_material(stage, path, base, gain, override)
    shader = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Shader"))
    x0, x1, y0, y1 = (float(v) for v in bg["ground"]["box"])
    x0, x1, y0, y1 = x0 + shift[0], x1 + shift[0], y0 + shift[1], y1 + shift[1]
    shader.GetInput("albedo").Set(str(bg["ground_albedo"]))
    shader.GetInput("tile").Set(Gf.Vec2f(1.0 / (x1 - x0), 1.0 / (y1 - y0)))
    shader.CreateInput("albedo_offset", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(-x0 / (x1 - x0), -y0 / (y1 - y0)))
    return mat


def apply_background(stage, bg: dict, shift=(0.0, 0.0, 0.0)) -> dict:
    """A measured or generated background (``reasoning.background.measure``) in place of the plain one. It is one terrain mesh
    with a collider whose faces belong to the declared ground layers, each with the material extracted from its
    photographed texels. The dome is lit by the photographed sky and the sun shines from the measured direction."""
    import numpy as np
    from pxr import Vt
    from ltreesim.tree_visuals import apply_semantics
    for path in (scene_builder.GROUND_PRIM, "/World/defaultLight"):     # the plain ground and light give way to the background's
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            prim.SetActive(False)
    data = np.load(bg["terrain"])
    if "face_layer" not in data or not bg.get("layers"):
        raise ValueError("the background has no ground layers yet (the background agent declares them with set_layers; run `background` first)")
    shift = np.asarray(shift if bg.get("frame") == "row" else (0.0, 0.0, 0.0), float)   # a background measured in the row frame moves with the row
    UsdGeom.Scope.Define(stage, "/World/Terrain")
    materials = bg.get("materials") or {}
    gain = [float(g) for g in bg.get("ground_gain", [1, 1, 1])]
    pts, faces, face_layer = data["points"] + shift, data["faces"], data["face_layer"]
    mesh = UsdGeom.Mesh.Define(stage, "/World/Terrain/ground")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1), dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0, 0, 1)] * len(pts)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(data["st"] + shift[:2], dtype=np.float32)))      # metres: the materials tile on it
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("none")
    apply_semantics(mesh.GetPrim(), "ground")
    fractions = [float(lay.get("fraction") or 0.0) for lay in bg["layers"]]
    base = int(np.argmax(fractions)) if any(fractions) else 0        # the dominant cover continues beyond the box (snow stays snow to the horizon)
    in_box = np.ones(len(faces), bool)              # the layers are measured inside the box
    if (bg.get("ground") or {}).get("box"):
        x0, x1, y0, y1 = (float(v) for v in bg["ground"]["box"])
        c = (data["points"][faces]).mean(axis=1)
        in_box = (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1)
    photographed_faces = in_box if bg.get("ground_albedo") and Path(bg["ground_albedo"]).exists() else np.zeros(len(faces), bool)
    for i, lay in enumerate(bg["layers"]):          # one GeomSubset per layer inside the box, with its own extracted material (one subset per face)
        mat = layer_material(stage, f"/World/Terrain/Looks/{lay['name']}", lay, gain, materials.get(lay["name"]) or {})
        if i == base:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants)   # the dominant layer: every face no subset claims
        idx = np.flatnonzero((face_layer == i) & in_box & ~photographed_faces)
        if len(idx) == 0 or i == base:
            continue
        subset = UsdGeom.Subset.CreateGeomSubset(mesh, lay["name"], UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(np.ascontiguousarray(idx, dtype=np.int32)))
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    photographed = int(photographed_faces.sum())
    in_box = photographed_faces
    if photographed:
        lay = bg["layers"][base]
        mat = photographed_material(stage, "/World/Terrain/Looks/photographed", bg, lay, gain, materials.get(lay["name"]) or {}, shift)
        subset = UsdGeom.Subset.CreateGeomSubset(mesh, "photographed", UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(np.ascontiguousarray(np.flatnonzero(in_box), dtype=np.int32)))
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    n_faces = len(faces)
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Sky"))
    dome.GetTextureFileAttr().Set(str(bg["sky"]))
    dome.GetIntensityAttr().Set(float(bg.get("dome_intensity", scene_builder.MEASURED_DOME_INTENSITY)))
    sg = [float(g) for g in bg.get("sky_gain", [1, 1, 1])]
    dome.CreateColorAttr().Set(Gf.Vec3f(*sg))
    if bg.get("sun") and float(bg.get("sun_intensity", 0)) > 0:
        add_sun(stage, bg["sun"], float(bg["sun_intensity"]), float(bg.get("sun_angle_deg", 0.53)))
    return {"terrain_faces": n_faces, "photographed_faces": photographed, "sky": Path(bg["sky"]).name, "sun": bool(bg.get("sun"))}


def add_sun(stage, sun: dict, intensity: float = scene_builder.MEASURED_SUN_INTENSITY, angle_deg: float = 0.53) -> None:
    """A distant light shining from the estimated sun direction (azimuth from +x towards +y, elevation above the horizon).
    ``angle_deg`` is its angular size (0.53 is the real sun and larger values soften the shadows' edges)."""
    az, el = math.radians(float(sun["azimuth_deg"])), math.radians(float(sun["elevation_deg"]))
    s = Gf.Vec3d(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    light = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/Sun"))
    light.CreateIntensityAttr().Set(float(intensity))
    light.CreateAngleAttr().Set(float(angle_deg))
    light.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.96, 0.9))
    z = s.GetNormalized()      # a distant light emits along its local -Z
    x = Gf.Cross(Gf.Vec3d(0, 0, 1), z)
    x = x.GetNormalized() if x.GetLength() > 1e-6 else Gf.Vec3d(1, 0, 0)
    y = Gf.Cross(z, x)
    m = Gf.Matrix4d(x[0], x[1], x[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, 0, 0, 0, 1)
    xf = UsdGeom.Xformable(light.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)


def compose(layout_path, out_dir) -> dict:
    """Compose the layout file into ``out_dir/scene.json`` and ``out_dir/scene.usd``. Returns a summary (prims, anchors tilted,
    pipes, missing variants, the background applied)."""
    layout = json.load(open(layout_path))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets_root = (PROJECT_ROOT / "asset" / "usd").resolve()
    scene = make_scene(layout)
    (out / "scene.json").write_text(json.dumps(scene_to_dict(scene), indent=1))
    usd_path = out / "scene.usd"
    if usd_path.exists():
        usd_path.unlink()
    stage = Usd.Stage.CreateNew(str(usd_path))
    prim_paths = scene_builder.build_scene(stage, scene_to_dict(scene), assets_root)
    fg = layout.get("foreground") or {}          # the foreground's tuned materials (the bark went in at build time)
    bgrec = layout.get("background") or {}
    posts_mtl = fg.get("posts") or (bgrec.get("materials") or {}).get("posts")
    if posts_mtl:
        gain = posts_mtl.get("gain") or (fg.get("bark") or {}).get("gain") or [1.0, 1.0, 1.0]
        tint_posts(stage, layout, posts_mtl, [float(g) for g in gain])
    n_anchors = tilt_anchors(stage, layout)
    n_pipes = darken_pipes(stage, layout)
    bg_summary = None
    if layout.get("background"):
        bg_summary = apply_background(stage, layout["background"], layout.get("shift", (0.0, 0.0, 0.0)))
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()
    missing = [o.variant for o in scene.objects if o.type == "apple_tree" and scene_builder._resolve_variant(Path(layout["trees_root"]), o.variant) is None]
    return {"scene_json": str(out / "scene.json"), "scene_usd": str(usd_path), "prims": len(prim_paths), "anchors_tilted": n_anchors,
            "pipes": n_pipes, "articulated": bool(layout.get("articulated")), "missing_variants": sorted(set(missing)),
            "background": bg_summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    print(json.dumps(compose(args.layout, args.out_dir)))


if __name__ == "__main__":
    main()
