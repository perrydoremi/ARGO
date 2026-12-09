"""USD stage construction from the scene JSON: ground, sky, physics scene, plants (static meshes or articulated
physics assets, per ``env_assets.plants.articulated``), trellis posts and wires, materials. Pure ``pxr``. Isaac-only
schemas are applied by name."""

from __future__ import annotations

import colorsys
import zlib
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from . import crops

TREES_SCOPE = "/World/Trees"
POLES_SCOPE = "/World/Poles"
WIRES_SCOPE = "/World/Wires"
GROUND_PRIM = "/World/Ground"
PHYSICS_SCENE = "/World/physicsScene"
PLANT_COLLISION_GROUP = "/World/CollisionGroups/plants"

#: Physics rate the articulated plant assets are calibrated at. Static scenes keep the default 60 Hz.
ARTICULATED_PHYSICS_HZ = 240
ARTICULATED_SUFFIX = "_articulated"
TREE_USD = "tree.usd"      #: the mesh of a tree file (``tree.json``) in its folder

#: MDL module with the leaf and fruit shaders (organs carry a flat ``displayColor``).
PLANT_MDL = Path(__file__).resolve().parent / "mdl" / "ScenePlant.mdl"
GROUND_MDL = Path(__file__).resolve().parent / "mdl" / "FieldGround.mdl"
LEAF_MATERIAL_PATH = "/World/Looks/LeafMaterial"
FRUIT_MATERIAL_PATH = "/World/Looks/FruitMaterial"
#: Organ prims by name (``wood`` / ``leaves`` per link, detachable apples ``fruit_<n>``, one ``fruits`` mesh in a static tree).
LEAF_PRIM_NAMES = ("leaves", "leaf", "foliage")
FRUIT_PRIM_NAMES = ("fruits", "fruit")
FRUIT_PRIM_PREFIX = "fruit_"
NON_BARK_PRIM_NAMES = LEAF_PRIM_NAMES + FRUIT_PRIM_NAMES + ("flower", "flowers")

#: OmniPBR inputs for the triplanar bark, on top of its texture set. ``env_assets.bark.shader`` overrides them.
BARK_SHADER_DEFAULTS = {
    "specular_level": 0.2,
    "ao_to_diffuse": 0.35,
    "bump_factor": 0.85,
    "albedo_desaturation": 0.3,
}
#: ``SceneLeaf`` / ``SceneFruit`` inputs.
LEAF_SHADER_DEFAULTS = {
    "albedo_gain": 1.0,
    "leaf_tint": (1.0, 0.92, 0.7),
    "roughness": 0.55,
    "specular": 0.45,
    "vein_strength": 0.3,
    "mottle_strength": 0.3,
}
FRUIT_SHADER_DEFAULTS = {
    "ground_color": (0.45, 0.38, 0.06),
    "ground_amount": 0.08,
    "stripe_strength": 0.4,
    "speckle_strength": 0.2,
    "speckle_size": 0.0012,
    "roughness": 0.4,
    "specular": 0.5,
    "coat": 0.2,
    "coat_roughness": 0.2,
}
#: Per-fruit skin colour (HSV), drawn from the fruit prim's path.
FRUIT_HUE_RANGE = (-0.015, 0.01)
FRUIT_SAT_RANGE = (0.9, 0.98)    #: an apple's colour saturation is drawn in this range
FRUIT_VAL_RANGE = (0.45, 0.8)    #: an apple's colour value is drawn in this range
FRUIT_PALE_SHARE = 0.06    #: this share of apples are shaded: paler and yellower


def _abs(path: Path) -> str:
    return str(Path(path).resolve())


def _apply_api(prim, api_name: str) -> None:
    """Apply an API schema by name (``PhysxCollisionAPI``, ``SemanticsAPI:class``, ...)."""
    prim.AddAppliedSchema(api_name)


def _set_attr(prim, name: str, type_name, value) -> None:
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, type_name)
    attr.Set(value)


def _define_reference(stage, prim_path: str, ref_path: str):
    prim = stage.DefinePrim(prim_path, "Xform")
    prim.GetReferences().AddReference(ref_path)
    return prim


def _set_xform_translate_rotate_z(prim, translation, z_degrees: float = 0.0):
    """Translate then yaw."""
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*translation))
    if z_degrees:
        xform.AddRotateZOp().Set(float(z_degrees))


def _apply_instance_label(prim, label: str) -> None:
    """Replicator semantics of kind ``instance`` (``tree_017``): every tree gets its own id in the segmentation."""
    _apply_api(prim, "SemanticsAPI:instance")
    _set_attr(prim, "semantic:instance:params:semanticType", Sdf.ValueTypeNames.String, "instance")
    _set_attr(prim, "semantic:instance:params:semanticData", Sdf.ValueTypeNames.String, label)


def _apply_semantics(prim, label: str) -> None:
    _apply_api(prim, "SemanticsAPI:class")
    _set_attr(prim, "semantic:class:params:semanticType", Sdf.ValueTypeNames.String, "class")
    _set_attr(prim, "semantic:class:params:semanticData", Sdf.ValueTypeNames.String, label)


def _add_collision_to_subtree(stage, root_path: str) -> None:
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim.IsValid():
        return
    for prim in Usd.PrimRange(root_prim):
        if prim.GetTypeName() == "Mesh":
            UsdPhysics.CollisionAPI.Apply(prim)
            _apply_api(prim, "PhysxCollisionAPI")


def is_articulated(prim) -> bool:
    """True for a plant built from its physics asset (a PhysX articulation root)."""
    return bool(prim and prim.IsValid() and prim.HasAPI(UsdPhysics.ArticulationRootAPI))


def articulated_asset(variant_dir: Path):
    """The variant's ``*_articulated.usd``, or None when it has none."""
    if not variant_dir.is_dir():
        return None
    found = sorted(variant_dir.glob(f"*{ARTICULATED_SUFFIX}.usd"))
    return found[0] if found else None


def configure_physics_scene(stage, articulated: bool) -> None:
    """The physics scene: TGS at 240 Hz with stabilization for articulated plants, the defaults otherwise."""
    scene = UsdPhysics.Scene.Define(stage, Sdf.Path(PHYSICS_SCENE))
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.8)
    prim = scene.GetPrim()
    _apply_api(prim, "PhysxSceneAPI")
    if not articulated:
        return
    _set_attr(prim, "physxScene:solverType", Sdf.ValueTypeNames.Token, "TGS")
    _set_attr(prim, "physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt, ARTICULATED_PHYSICS_HZ)
    _set_attr(prim, "physxScene:enableStabilization", Sdf.ValueTypeNames.Bool, True)
    _set_attr(prim, "physxScene:enableCCD", Sdf.ValueTypeNames.Bool, False)
    _set_attr(prim, "physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool, False)
    _set_attr(prim, "physxScene:broadphaseType", Sdf.ValueTypeNames.Token, "MBP")


def filter_plant_collisions(stage) -> None:
    """Plants do not collide with each other (interlocking canopies would throw links around). They still collide
    with the ground, posts and wires."""
    group = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(PLANT_COLLISION_GROUP))
    group.CreateFilteredGroupsRel().SetTargets([Sdf.Path(PLANT_COLLISION_GROUP)])
    group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([Sdf.Path(TREES_SCOPE)])


def _bind_material_to_meshes(
    stage,
    root_prim_path: str,
    material_path: str,
    skip_names: tuple = (),
) -> None:
    """Bind a material to every mesh under ``root`` except those named in ``skip_names``."""
    root = stage.GetPrimAtPath(root_prim_path)
    if not root.IsValid():
        return
    material = UsdShade.Material(stage.GetPrimAtPath(material_path))
    if not material:
        return
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or prim.GetName() in skip_names:
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )


# ------------------------------------------------------------------ environment
PLAIN_GROUND_M = 1000.0          #: the plain ground plane reaches this far (to the horizon from a walking camera)
PLAIN_GROUND_GREY = 0.35    #: the plain scene's ground grey (linear)
DEFAULT_DISTANT_INTENSITY = 1000.0   #: the plain scene's distant light, a third of Isaac Sim's default (no clipping at the fixed exposure)
DEFAULT_DOME_INTENSITY = 300.0       #: a plain white dome, so that the sky is not black and shadows are not
MEASURED_DOME_INTENSITY = 1000.0     #: the measured background's sky light before its fitted gains (``reasoning.background.measure``)
MEASURED_SUN_INTENSITY = 3000.0      #: the measured background's sun when the agent sets one


def build_environment(stage, scene: dict) -> None:
    """The plain environment (a flat grey ground plane, a distant light and a plain white dome) and the physics scene.
    A measured or generated background replaces the plane and the lights (``scene_compose.apply_background``)."""
    env = scene["env_assets"]
    stage.DefinePrim("/World", "Xform")
    ground = stage.DefinePrim(GROUND_PRIM, "Xform")
    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(f"{GROUND_PRIM}/plane"))
    L = PLAIN_GROUND_M
    mesh.CreatePointsAttr([Gf.Vec3f(-L, -L, 0), Gf.Vec3f(L, -L, 0), Gf.Vec3f(L, L, 0), Gf.Vec3f(-L, L, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateExtentAttr([Gf.Vec3f(-L, -L, 0), Gf.Vec3f(L, L, 0)])
    mat = _create_mdl_material(stage, "/World/Looks/PlainGround", _abs(GROUND_MDL), "FieldGround",
                               {"tint": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(PLAIN_GROUND_GREY, PLAIN_GROUND_GREY, PLAIN_GROUND_GREY))})
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(mat)))
    _apply_semantics(ground, "ground")

    sun = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/defaultLight"))
    sun.CreateIntensityAttr().Set(DEFAULT_DISTANT_INTENSITY)
    sun.CreateAngleAttr().Set(0.53)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(0.0, 45.0, 225.0))    # from the south-west, 45 deg up
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Sky"))
    dome.CreateIntensityAttr().Set(DEFAULT_DOME_INTENSITY)

    plants_env = env.get("plants") or {}
    configure_physics_scene(stage, bool(plants_env.get("articulated", False)))
    _add_collision_to_subtree(stage, GROUND_PRIM)


# -------------------------------------------------------------------- materials
def _create_mdl_material(stage, material_path: str, module: str, identifier: str, inputs: dict) -> str:
    """A material with the MDL ``identifier`` of ``module`` as surface. ``inputs`` maps ``name -> (Sdf type, value)``."""
    stage.DefinePrim("/World/Looks", "Scope")
    material = UsdShade.Material.Define(stage, Sdf.Path(material_path))
    shader = UsdShade.Shader.Define(stage, Sdf.Path(f"{material_path}/Shader"))
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(module, "mdl")
    shader.SetSourceAssetSubIdentifier(identifier, "mdl")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    for name, (type_name, value) in inputs.items():
        shader.CreateInput(name, type_name).Set(value)
    return material_path


def _create_omnipbr_material(stage, material_path: str, inputs: dict) -> str:
    return _create_mdl_material(stage, material_path, "OmniPBR.mdl", "OmniPBR", inputs)


def _typed_inputs(values: dict) -> dict:
    """``name -> value`` (bool, number or RGB triple) to ``name -> (Sdf type, value)``."""
    typed = {}
    for name, value in values.items():
        if isinstance(value, bool):
            typed[name] = (Sdf.ValueTypeNames.Bool, value)
        elif isinstance(value, (int, float)):
            typed[name] = (Sdf.ValueTypeNames.Float, float(value))
        elif isinstance(value, (list, tuple)) and len(value) == 3:
            typed[name] = (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*[float(c) for c in value]))
        else:
            raise TypeError(f"shader input {name}: unsupported value {value!r}")
    return typed


PLAIN_BARK = {"diffuse_color_constant": (0.30, 0.25, 0.20), "reflection_roughness_constant": 0.85, "specular_level": 0.1}    #: the plain scene's bark material before the tune


def create_plain_bark_material(stage) -> str:
    """Plain wood for every trunk and branch before the row's bark is extracted (the tune stage)."""
    return _create_omnipbr_material(stage, "/World/Looks/Bark", _typed_inputs(PLAIN_BARK))


def create_bark_material(stage, assets_root: Path, bark_cfg: dict) -> str:
    tex_dir = assets_root / bark_cfg["textures_dir"]
    inputs = {
        "diffuse_texture": (Sdf.ValueTypeNames.Asset, _abs(tex_dir / bark_cfg["albedo"])),
        "normalmap_texture": (Sdf.ValueTypeNames.Asset, _abs(tex_dir / bark_cfg["normal"])),
        "reflectionroughness_texture": (
            Sdf.ValueTypeNames.Asset,
            _abs(tex_dir / bark_cfg["roughness"]),
        ),
        "reflection_roughness_texture_influence": (Sdf.ValueTypeNames.Float, 1.0),
    }
    for key in ("project_uvw", "world_or_object"):
        if key in bark_cfg:
            inputs[key] = (Sdf.ValueTypeNames.Bool, bool(bark_cfg[key]))
    shading = dict(BARK_SHADER_DEFAULTS)
    shading.update(bark_cfg.get("shader", {}))
    inputs.update(_typed_inputs(shading))
    ts = bark_cfg.get("texture_scale")
    if ts is not None and len(ts) == 2:
        inputs["texture_scale"] = (
            Sdf.ValueTypeNames.Float2,
            Gf.Vec2f(float(ts[0]), float(ts[1])),
        )
    return _create_omnipbr_material(
        stage, bark_cfg.get("material_path", "/World/Looks/BarkMaterial"), inputs
    )


def create_pole_material(stage, assets_root: Path, poles_cfg: dict) -> str:
    tex_dir = assets_root / poles_cfg["textures_dir"]
    albedo = tex_dir / poles_cfg["albedo"]
    normal = tex_dir / poles_cfg["normal"]
    for p in (albedo, normal):
        if not p.exists():
            raise FileNotFoundError(f"Pole texture not found: {p}")
    path = _create_omnipbr_material(
        stage,
        poles_cfg.get("material_path", "/World/Looks/PoleMaterial"),
        {
            "diffuse_texture": (Sdf.ValueTypeNames.Asset, _abs(albedo)),
            "normalmap_texture": (Sdf.ValueTypeNames.Asset, _abs(normal)),
        },
    )
    # a normal map holds directions, not colour: read as colour it tilts every normal of the post the same way
    UsdShade.Shader.Get(stage, f"{path}/Shader").GetInput("normalmap_texture").GetAttr().SetColorSpace("raw")
    return path


def create_leaf_material(stage) -> str:
    """``SceneLeaf``: an opaque veined leaf in the leaf's ``displayColor``."""
    return _create_mdl_material(stage, LEAF_MATERIAL_PATH, _abs(PLANT_MDL), "SceneLeaf", _typed_inputs(LEAF_SHADER_DEFAULTS))


def create_fruit_material(stage) -> str:
    """``SceneFruit``: waxy apple skin over the fruit's ``displayColor``."""
    return _create_mdl_material(stage, FRUIT_MATERIAL_PATH, _abs(PLANT_MDL), "SceneFruit", _typed_inputs(FRUIT_SHADER_DEFAULTS))


def _is_leaf_prim(prim) -> bool:
    return prim.IsA(UsdGeom.Mesh) and prim.GetName() in LEAF_PRIM_NAMES


def _is_fruit_prim(prim) -> bool:
    name = prim.GetName()
    return prim.IsA(UsdGeom.Gprim) and (name in FRUIT_PRIM_NAMES or name.startswith(FRUIT_PRIM_PREFIX))


def fruit_skin_color(prim_path: str) -> Gf.Vec3f:
    """Linear RGB skin colour of a fruit, deterministic in its prim path."""
    h = zlib.crc32(prim_path.encode())
    u = [((h >> (8 * i)) & 0xFF) / 255.0 for i in range(4)]
    hue = (FRUIT_HUE_RANGE[0] + u[0] * (FRUIT_HUE_RANGE[1] - FRUIT_HUE_RANGE[0])) % 1.0
    sat = FRUIT_SAT_RANGE[0] + u[1] * (FRUIT_SAT_RANGE[1] - FRUIT_SAT_RANGE[0])
    val = FRUIT_VAL_RANGE[0] + u[2] * (FRUIT_VAL_RANGE[1] - FRUIT_VAL_RANGE[0])
    if u[3] < FRUIT_PALE_SHARE:      # shaded fruit: yellower, paler
        hue = (hue + 0.03 + 0.04 * u[3] / FRUIT_PALE_SHARE) % 1.0
        sat -= 0.12
        val = max(val, 0.65)
    return Gf.Vec3f(*colorsys.hsv_to_rgb(hue, sat, val))


def bind_organ_materials(stage, root_prim_path: str, leaf_material_path: str, fruit_material_path: str) -> None:
    """Bind the leaf and fruit materials to the organ prims under ``root``. Every ``fruit_<n>`` prim gets its own ``displayColor``."""
    root = stage.GetPrimAtPath(root_prim_path)
    if not root.IsValid():
        return
    leaf = UsdShade.Material(stage.GetPrimAtPath(leaf_material_path))
    fruit = UsdShade.Material(stage.GetPrimAtPath(fruit_material_path))
    for prim in Usd.PrimRange(root):
        if leaf and _is_leaf_prim(prim):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(leaf, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        elif fruit and _is_fruit_prim(prim):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(fruit, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            if prim.GetName().startswith(FRUIT_PRIM_PREFIX):
                primvar = UsdGeom.Gprim(prim).CreateDisplayColorPrimvar(UsdGeom.Tokens.constant)
                primvar.Set([fruit_skin_color(prim.GetPath().pathString)])


# ---------------------------------------------------------------------- objects
def _sanitize(name: str) -> str:
    """A string usable as a USD prim name (a leading digit is prefixed)."""
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    if not out:
        return "_"
    if out[0].isdigit():
        out = "_" + out
    return out


def _resolve_variant(root: Path, variant: str):
    """Variant name -> its USD directory or file, or None when missing."""
    if not variant:
        return None
    candidate = root / variant
    if candidate.is_dir():
        return candidate
    usd_file = candidate.with_suffix(".usd")
    if usd_file.is_file():
        return usd_file
    return None


def _list_variants(root: Path) -> list:
    """Fallback variant list: subdirectories, else flat ``.usd`` files."""
    if not root.is_dir():
        return []
    dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if dirs:
        return dirs
    return sorted(root.glob("*.usd"))


def build_plant(
    stage,
    tree_dir: Path,
    tree_prim_path: str,
    position,
    rotation_z: float = 0.0,
    semantic_class: str = "tree",
    articulated: bool = False,
) -> bool:
    """Reference one plant (a directory of part ``.usd`` files or one file) under ``tree_prim_path``. With
    ``articulated`` the variant's ``*_articulated.usd`` is referenced instead, so the prim is the articulation root
    and its root joint holds the plant at the placed pose. Returns True when the physics asset was used."""
    tree_prim = stage.DefinePrim(tree_prim_path, "Xform")
    _apply_instance_label(tree_prim, tree_prim_path.rsplit("/", 1)[-1])      # tree_017: the per-tree instance mask's number
    physics_asset = articulated_asset(tree_dir) if articulated else None
    if articulated and physics_asset is None:
        raise FileNotFoundError(f"{tree_dir}: no *{ARTICULATED_SUFFIX}.usd; a physics scene never falls back to a static tree")
    if physics_asset is not None:
        tree_prim.GetReferences().AddReference(_abs(physics_asset))
        _apply_semantics(tree_prim, semantic_class)
    else:
        if tree_dir.is_file():
            parts = [tree_dir]
        elif (tree_dir / TREE_USD).exists():       # a tree file's folder: its mesh, not the traced skeleton's beside it
            parts = [tree_dir / TREE_USD]
        else:                                       # a library plant: every part file
            parts = [p for p in sorted(tree_dir.glob("*.usd"))
                     if not p.stem.endswith(ARTICULATED_SUFFIX)]
        for usd_path in parts:
            part_name = _sanitize(usd_path.stem)
            part_prim = stage.DefinePrim(f"{tree_prim_path}/{part_name}", "Xform")
            part_prim.GetReferences().AddReference(_abs(usd_path))
            _apply_semantics(part_prim, semantic_class)
    _set_xform_translate_rotate_z(tree_prim, position, rotation_z)
    return physics_asset is not None


def build_pole(stage, pole_prim_path: str, pole_usd: Path, position, height_m: float = 0.0, diameter_m: float = 0.0) -> None:
    """Reference one trellis post, scaled from its authored size to ``height_m`` / ``diameter_m``."""
    pole_prim = _define_reference(stage, pole_prim_path, _abs(pole_usd))
    _set_xform_translate_rotate_z(pole_prim, position)
    if height_m or diameter_m:
        rng = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            .ComputeLocalBound(pole_prim)
            .ComputeAlignedRange()
        )
        if not rng.IsEmpty():
            size = rng.GetMax() - rng.GetMin()
            sz = height_m / size[2] if height_m and size[2] > 0 else 1.0
            sxy = diameter_m / max(size[0], size[1]) if diameter_m and max(size[0], size[1]) > 0 else 1.0
            UsdGeom.Xformable(pole_prim).AddScaleOp().Set(Gf.Vec3f(sxy, sxy, sz))
    _add_collision_to_subtree(stage, pole_prim_path)
    _apply_semantics(pole_prim, "pole")


def build_wire(stage, wire_prim_path: str, position, scale_xyz, rotation_z: float = 0.0) -> None:
    wire_prim = stage.DefinePrim(wire_prim_path, "Xform")
    wire_geom_path = f"{wire_prim_path}/WireGeom"
    wire_geom = UsdGeom.Cylinder.Define(stage, Sdf.Path(wire_geom_path))
    wire_geom.CreateRadiusAttr(1.0)
    wire_geom.CreateHeightAttr(1.0)
    wire_geom.CreateAxisAttr(UsdGeom.Tokens.z)
    wire_geom.CreateDisplayColorAttr().Set([Gf.Vec3f(0.35, 0.35, 0.35)])

    xform = UsdGeom.Xformable(wire_prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    if rotation_z:
        xform.AddRotateZOp().Set(float(rotation_z))
    xform.AddRotateYOp().Set(90.0)      # the cylinder's axis to +X, along the row
    xform.AddScaleOp().Set(
        Gf.Vec3f(float(scale_xyz[0]), float(scale_xyz[1]), float(scale_xyz[2]))
    )

    wire_geom_prim = stage.GetPrimAtPath(wire_geom_path)
    UsdPhysics.CollisionAPI.Apply(wire_geom_prim)
    _apply_api(wire_geom_prim, "PhysxCollisionAPI")
    _apply_semantics(wire_prim, "wire")


# ------------------------------------------------------------------- full build
def build_scene(stage, scene: dict, assets_root: Path) -> dict:
    """The whole scene from its dict. Returns ``{object_id: prim_path}``."""
    assets_root = Path(assets_root)
    env = scene["env_assets"]

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    build_environment(stage, scene)

    plants_env = env["plants"]
    trees_rel = plants_env["root_default"]
    trees_root = (
        Path(trees_rel) if Path(trees_rel).is_absolute() else assets_root / trees_rel
    )
    crop = crops.get(plants_env.get("crop"))
    semantic_class = crop.semantic_class
    articulated = bool(plants_env.get("articulated", False))
    pole_usd = assets_root / env["poles"]["usd_default"]

    stage.DefinePrim(TREES_SCOPE, "Xform")
    stage.DefinePrim(POLES_SCOPE, "Xform")
    stage.DefinePrim(WIRES_SCOPE, "Xform")

    prim_paths = {}
    static_plants = []
    objects = scene.get("objects", [])
    tree_variants = None
    for obj in objects:
        obj_id = _sanitize(obj["id"])
        pos = obj.get("position", {})
        x, y, z = float(pos.get("x", 0)), float(pos.get("y", 0)), float(pos.get("z", 0))
        rot = float(obj.get("rotation_z", 0.0))
        if crops.is_plant(obj["type"]):
            tree_dir = _resolve_variant(trees_root, obj.get("variant", ""))
            if tree_dir is None:
                if tree_variants is None:
                    tree_variants = _list_variants(trees_root)
                if not tree_variants:
                    raise FileNotFoundError(f"No plant variants under {trees_root}")
                tree_dir = tree_variants[len(prim_paths) % len(tree_variants)]
            prim_path = f"{TREES_SCOPE}/{obj_id}"
            physical = build_plant(
                stage, tree_dir, prim_path, (x, y, z), rot, semantic_class,
                articulated=articulated,
            )
            if not physical:
                static_plants.append(prim_path)
        elif obj["type"] == "pole":
            prim_path = f"{POLES_SCOPE}/{obj_id}"
            build_pole(
                stage, prim_path, pole_usd, (x, y, z),
                height_m=float(env["poles"].get("height_m", 0.0) or 0.0),
                diameter_m=float((obj.get("dimensions") or {}).get("width") or env["poles"].get("diameter_m", 0.0) or 0.0),   # the object's own width, else the scene's
            )
        elif obj["type"] == "wire":
            prim_path = f"{WIRES_SCOPE}/{obj_id}"
            build_wire(stage, prim_path, (x, y, z), obj.get("scale") or [0.006, 0.006, 1.0], rot)
        else:
            continue
        prim_paths[obj["id"]] = prim_path

    if any(crops.is_plant(o["type"]) for o in objects):
        bark_mtl = create_bark_material(stage, assets_root, env["bark"]) if env.get("bark") else create_plain_bark_material(stage)
        _bind_material_to_meshes(stage, TREES_SCOPE, bark_mtl, skip_names=NON_BARK_PRIM_NAMES)
        bind_organ_materials(stage, TREES_SCOPE, create_leaf_material(stage), create_fruit_material(stage))
        for prim_path in static_plants:      # articulated plants carry their own colliders
            _add_collision_to_subtree(stage, prim_path)
        filter_plant_collisions(stage)
    if any(o["type"] == "pole" for o in objects):
        create_pole_material(stage, assets_root, env["poles"])
        for obj in objects:
            if obj["type"] == "pole":
                _bind_material_to_meshes(
                    stage,
                    prim_paths[obj["id"]],
                    env["poles"].get("material_path", "/World/Looks/PoleMaterial"),
                )
    return prim_paths
