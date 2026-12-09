"""The physics operator ``Phys(T)``: a tree file written as one articulated USD asset.

``ArticulatedOptions`` is the request file's ``"articulated"`` block and the MCP ``articulated_options`` argument. It
resolves to the material, segmentation and solver settings of ``tree_physics``. It is stamped into ``meta.json`` so
that a cached asset is rebuilt when it changes, and it does not affect the cohort hash. ``export_articulated_usd``
wraps ``tree_physics.build_articulated_tree`` into one referenceable file. The file holds capsule links, D6 joints
and materials, the ``tree.usd`` geometry cut into per-link pieces (``tree_visuals``), the tree's apples on their
stems (``fruits``) and the leaves of its buds when they are shown (``leaves``). Scene-level prims (physics scene,
ground, lights) are not part of the asset.

Reference the asset under a translated ``Xform``. The fixed root joint holds it at the placed pose.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom

from . import tree_visuals
from .assets import OrganAssets
from .fruits import FruitLoads, Fruits, attach_fruit_physics
from .leaves import Leaves, attach_leaf_pieces, build_leaves
from .links import SegmentationConfig
from .params import Overrides, build
from .tree import Tree
from .tree_physics import BUILDER_VERSION, MaterialParams, SolverParams, build_articulated_tree
from .usd import set_attr

ROOT_PRIM = "/tree_articulated"
MAX_SUMMARY_WARNINGS = 20
SEMANTIC_LABEL = "tree"


@dataclass
class ArticulatedOptions(Overrides):
    """The request's ``articulated`` block (``enabled`` is consumed by ``from_request``). The tree's apples always hang on the physics tree with their ``fruits.physics``. Leaves ride on the links as visuals."""

    #: Max links per tree (``SegmentationConfig.max_links``). None means unlimited.
    max_links: int | None = 240
    #: Split ``tree.usd`` into per-link mesh pieces so the real bark/leaves
    #: geometry follows the links. The capsule colliders become render guides.
    mesh_visuals: bool = True
    show_colliders: bool = False
    #: Field overrides for MaterialParams / SegmentationConfig / SolverParams
    #: (keys must exist on the dataclass).
    material: dict = field(default_factory=dict)
    segmentation: dict = field(default_factory=dict)
    solver: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- parsing

    @classmethod
    def from_request(cls, value, warn=None) -> "ArticulatedOptions | None":
        """Parse ``articulated`` as written in a request. false or None gives None (static only), true gives the defaults and an object gives its options. An object with ``"enabled": false`` gives None. Unknown keys warn and are ignored."""
        warn = warn or (lambda msg: None)
        if isinstance(value, ArticulatedOptions):
            return value
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if not isinstance(value, dict):
            raise ValueError('"articulated" must be true/false or an object of options')
        if not value.get("enabled", True):
            return None
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {}
        for key, item in value.items():
            if key == "enabled":
                continue
            if key not in known:
                warn(f"unknown articulated option {key!r} is ignored (expected: {sorted(known)})")
                continue
            kwargs[key] = copy.deepcopy(item)
        return build(cls, kwargs)

    def validate(self) -> None:
        if self.max_links is not None and int(self.max_links) < 20:
            raise ValueError("max_links must be >= 20 (a trunk alone needs 8 links)")
        for name in ("material", "segmentation", "solver"):
            if not isinstance(getattr(self, name), dict):
                raise ValueError(f'"{name}" must be an object of field overrides')
        # Resolve every block now so a wrong field or value fails at parse time.
        self.material_params(), self.segmentation_config(), self.solver_params()

    # ------------------------------------------------------------- resolvers

    def material_params(self):
        return build(MaterialParams, dict(self.material))

    def segmentation_config(self):
        return build(SegmentationConfig, {"max_links": self.max_links, **self.segmentation})

    def solver_params(self):
        return build(SolverParams, dict(self.solver))


# ------------------------------------------------------------------- asset


def export_articulated_usd(
    tree_path: str | Path,
    out_path: str | Path,
    options: ArticulatedOptions | dict | bool | None = None,
    mesh_path: str | Path | None = None,
    warn=None,
    leaves: Leaves | None = None,
    fruits: Fruits | None = None,
    assets: OrganAssets | None = None,
    release_over_rupture: bool = False,
) -> dict:
    """Author ``out_path`` from a tree file and return a summary dict.

    ``options`` (``ArticulatedOptions`` or its request form) supplies the material/segmentation/solver parameters.
    ``mesh_path`` (the variant's ``tree.usd``) enables the per-link mesh pieces. The apples are the tree's fruit
    organs, loaded per ``fruits.physics``. The leaves are built from the tree's buds when ``leaves.show``. ``assets``
    names the apple USD file and, through ``tree.usd``, the flower USD file referenced in place of the procedural
    shapes. ``release_over_rupture`` keeps every joint beyond its rupture angle out of the articulation, so that a
    driver can break the branch beyond it off (``build_articulated_tree``). The summary counts them as
    ``releasable_joints``.

    The summary (stored as ``meta.json["articulated"]``) records the builder version, the options and every
    parameter the asset was built with, so that a stale cached asset is rebuilt.
    """
    warn = warn or (lambda msg: None)
    options = ArticulatedOptions.from_request(True if options is None else options, warn=warn)
    if options is None:
        raise ValueError("options must not disable the articulated asset")
    tree_path = Path(tree_path)
    out_path = Path(out_path)
    tree = Tree.load(tree_path)
    if out_path.exists():
        out_path.unlink()  # rebuilding a stale asset

    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, ROOT_PRIM)
    stage.SetDefaultPrim(root.GetPrim())

    material = options.material_params()
    seg_cfg = options.segmentation_config()
    solver = options.solver_params()
    looks_path = f"{ROOT_PRIM}/Looks"
    physics_material_path = f"{looks_path}/WoodPhysics"

    leaves = leaves or Leaves()
    fruits = fruits or Fruits()
    # The apples load the links before the joints are authored so the static checks see them. The sag-free rest
    # angles hold the wood alone: the apples bend the branches they hang on.
    loads = FruitLoads(tree, fruits.physics)
    result = build_articulated_tree(
        stage,
        tree,
        root_path=ROOT_PRIM,
        position=(0.0, 0.0, 0.0),
        rotation_z=0.0,
        material=material,
        seg_cfg=seg_cfg,
        solver=solver,
        physics_material_path=physics_material_path,
        articulation=True,
        source=tree_path.name,
        organ_loads=loads,
        release_over_rupture=release_over_rupture,
    )
    organ_summary = attach_organs(stage, result, loads, material, solver, looks_path, fruits, assets)

    visuals: dict = {}
    leaf_summary = None
    leaf_set = build_leaves(tree, leaves.placement, leaves.appearance) if leaves.show and tree.of_type("bud") else None
    mesh_path = Path(mesh_path) if mesh_path else None
    if options.mesh_visuals and mesh_path is not None:
        if mesh_path.is_file():
            meshes = tree_visuals.load_tree_meshes(mesh_path)
            meshes.pop("fruits", None)   # apples are authored from the tree's fruit organs
            meshes.pop("leaves", None)   # leaves are rebuilt from the buds (or not shown)
            bark = _bark_material(stage, looks_path, assets)
            visuals = tree_visuals.attach_visuals(
                stage, result, meshes, looks_path=looks_path,
                hide_colliders=not options.show_colliders, bark_material=bark)
        else:
            warn(f"{mesh_path.name} missing: capsule visuals only")
    if options.mesh_visuals and leaf_set is not None:
        leaf_summary = attach_leaf_pieces(stage, result, tree, leaf_set, looks_path, leaves.appearance)
    tree_visuals.apply_semantics(root.GetPrim(), SEMANTIC_LABEL)

    stage.GetRootLayer().Save()
    warnings = result.warnings + organ_summary.get("warnings", [])
    if len(warnings) > MAX_SUMMARY_WARNINGS:
        warnings = warnings[:MAX_SUMMARY_WARNINGS] + [
            f"... {len(warnings) - MAX_SUMMARY_WARNINGS} more"]
    return {
        "root_prim": ROOT_PRIM,
        "links": len(result.link_paths),
        "joints": len(result.joint_paths),
        "tips": len(result.tip_link_paths),
        "builder_version": BUILDER_VERSION,
        "options": options.to_dict(),
        "material": asdict(material),
        "segmentation": asdict(result.segmentation.config),
        "segmentation_coarsened": result.segmentation.attempts,
        "folded_organs": len(result.segmentation.folded),
        "link_budget_met": result.segmentation.budget_met,
        "solver": asdict(solver),
        "tree_physics": tree.physics,
        "total_mass_kg": round(float(result.statics.link_mass.sum()), 4),
        "max_drive_target_deg": round(float(result.max_drive_target_deg), 2),
        "clamped_joints": result.statics.clamped_joints,
        "over_rupture_joints": result.statics.over_rupture_joints,
        "releasable_joints": len(result.releasable_joint_paths),
        "unstable_joints": result.statics.unstable_joints,
        "max_rupture_margin": round(float(result.statics.max_rupture_margin), 3),
        "max_stability_ratio": round(float(result.statics.max_stability_ratio), 3),
        "visuals": visuals,
        "mesh_source": mesh_path.name if mesh_path and visuals else None,
        "organs": {k: v for k, v in organ_summary.items() if k != "warnings"},
        "leaves": leaf_summary,
        "assets": assets.to_dict() if assets is not None else None,
        "semantics": f"class:{SEMANTIC_LABEL}",
        "warnings": warnings,
    }


def attach_organs(stage, result, loads: FruitLoads, material, solver, looks_path: str, fruits: Fruits,
                  assets: OrganAssets | None = None) -> dict:
    """Put the apples that ``loads`` mapped onto the links on the asset and record the totals on the root prim.
    Returns ``{"fruits", "warnings"}``."""
    warnings: list = []
    fruit_summary = attach_fruit_physics(stage, result, loads, material, solver, looks_path, fruits.appearance, assets)
    root = stage.GetPrimAtPath(result.root_path)
    set_attr(root, "orchard:fruitCount", Sdf.ValueTypeNames.Int, fruit_summary["count"], custom=True)
    set_attr(root, "orchard:fruitDetachable", Sdf.ValueTypeNames.Bool,
              bool(loads.physics.detachable and fruit_summary["count"]), custom=True)
    set_attr(root, "orchard:organMass", Sdf.ValueTypeNames.Float, float(fruit_summary["mass_kg"]), custom=True)
    unattached = fruit_summary["count"] - fruit_summary["attached"]
    if unattached:
        warnings.append(f"{unattached} apple(s) hang on organs with no links")
    return {"fruits": fruit_summary, "warnings": warnings}


def _bark_material(stage, looks_path: str, assets: OrganAssets | None = None):
    """The textured bark of ``assets`` (``Looks/Bark_textured``, the wood pieces' ``st``), else None (matte wood colour)."""
    if assets is not None and assets.bark:
        from .assets import relative_asset_path
        from .usd import texture_material
        return texture_material(stage, f"{looks_path}/Bark_textured", relative_asset_path(assets.bark, stage.GetRootLayer()))
    return None
