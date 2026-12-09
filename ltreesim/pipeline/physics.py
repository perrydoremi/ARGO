"""The physics stage: the simulation readiness of a scene, checked through the Isaac scene service.

The check (``scenesim.scene_physics_check``: grounding, link drift and NaNs) runs on the scene's articulated copy
``scenes/<scene>/<scene>_physics/``, built when missing. The verdict is ``scenes/<scene>/evaluate/physics.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from argo import config

log = logging.getLogger("argo.physics")


def physics_assets(row: str, trees: str, refine_tag: str = "") -> int:
    """The physics asset (``tree_articulated.usd``) of every tree of the list that ``trees`` names, built where missing.
    The initial and refined variants go through their own builders. A grown step's trees are built on their existing
    meshes, which carry the leaves, flowers and apples and are never rewritten."""
    from refinement import refine
    from argo import scene as scene_mod, treefit
    source, refined = scene_mod.resolve_trees(trees, refine_tag)
    if not source.startswith("grown"):
        n = treefit.ensure_articulated(row)
        return n + (refine.ensure_articulated(row, refine_tag) if refined else 0)
    n = 0
    for t in treefit.load_fit(row, source)["trees"]:
        d = Path(t["variant_dir"])
        if not (d / "tree_articulated.usd").exists():
            from ltreesim.tools.tree_mesh import mesh_tree
            mesh_tree(t["tree"], d, articulated_only=True)
        n += (d / "tree_articulated.usd").exists()
    log.info("%s: %d trees of %s carry a physics asset", row, n, source)
    return n


def physics_scene(row: str, scene: str = config.FINAL_SCENE, force: bool = False) -> tuple[str, Path]:
    """The articulated copy of ``scene`` for the physics check, ``scenes/<scene>/<scene>_physics/``. It has the same
    trees and background and is built as that scene was, with every tree an articulation (its physics asset built where
    missing). Returns ``(name, directory)``. An existing copy is kept unless ``force``."""
    from argo import scene as scene_mod
    trees, background, _, refine_tag = scene_mod.parse_name(scene)
    name = f"{scene}_physics"
    out = config.scene_dir(row, scene) / name
    if not force and (out / "scene.json").exists():
        return name, out
    physics_assets(row, trees, refine_tag)
    opts = {"n_background": 3, "seed": 0}          # the scene's own build options, when it exists
    src = config.scene_dir(row, scene) / "layout.json"
    if src.exists():
        build = json.loads(src.read_text()).get("build", {})
        opts.update({k: build[k] for k in opts if k in build})
    scene_mod.build_layout(row, trees=trees, background=background, articulated=True, refine_tag=refine_tag, name=name, out_dir=out, **opts)
    scene_mod.compose(row, name, out_dir=out)
    return name, out


def check(row: str, scene: str = config.FINAL_SCENE, steps: int | None = None, views: bool = True, force: bool = False) -> dict:
    """The physics check of ``scene`` on its articulated copy (``physics_scene``) through the run's Isaac scene service (``argo.isaac``).
    The verdict goes to ``scenes/<scene>/evaluate/physics.json``."""
    from argo import isaac
    from scenesim import scene_physics_check
    _, pd = physics_scene(row, scene, force)
    ev = config.scene_dir(row, scene) / "evaluate"
    ev.mkdir(exist_ok=True)
    out = ev / "physics.json"
    own = None
    if isaac.enabled():
        bridge = isaac.bridge()
    else:                                       # the service for this check alone
        bridge = own = isaac.start()
    try:
        summary = scene_physics_check.check(bridge, pd / "scene.json", out, steps=steps, views_dir=ev / "views" if views else None)
        log.info("%s physics: stable=%s, %s articulations / %s links, unstable %s, grounding %s, worst drift %s, %s s simulated",
                 row, summary.get("stable"), summary.get("num_articulated"), summary.get("num_links"), summary.get("unstable"),
                 summary.get("grounding"), summary.get("worst_link_drift"), summary.get("sim_seconds"))
    finally:
        if own is not None:
            isaac.stop()
    n_trees = sum(o.get("kind") == "tree" for o in json.loads((pd / "layout.json").read_text())["objects"])
    if summary.get("num_articulated") != n_trees:
        raise RuntimeError(f"{row}/{scene}: {summary.get('num_articulated')} of {n_trees} trees simulated (see {out})")
    return json.loads(out.read_text())
