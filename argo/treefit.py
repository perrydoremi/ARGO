"""The row's tree lists for the scene stages.

``trees/initial.json`` holds the layout's initial simulated trees (``scene --init``) and their files are linked in the
variants folder. ``load_fit`` also reads the lists of the grown trees and ``ensure_articulated`` builds the physics assets.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from argo import config

from reconstruction import recon

log = logging.getLogger("argo.treefit")


def variants_root(row: str) -> Path:
    d = config.row_dir(row) / "trees" / "variants"
    d.mkdir(parents=True, exist_ok=True)
    return d


def link_variant(row: str, variant_dir, name: str) -> Path:
    """``variants/<name>`` -> the variant directory."""
    link = variants_root(row) / name
    target = Path(variant_dir).resolve()
    if link.is_symlink() or link.exists():
        if link.is_symlink() and Path(os.readlink(link)).resolve() == target:
            return link
        link.unlink() if link.is_symlink() or link.is_file() else None
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)
    return link


def _indexed(trees: list) -> list:
    """Sorted along the row and numbered: ``index`` is the tree's identity in every later stage."""
    trees = sorted(trees, key=lambda t: t["x_m"])
    for k, t in enumerate(trees):
        t["index"] = k
    return trees


def initial_list(row: str) -> dict:
    """``trees/initial.json``: the layout's initial simulated trees as the scene's tree list, their files linked as
    ``variants/initial_<k>``. A tree the measurement could not trace is left out of the scene."""
    capture = config.fit_capture(row)
    lay = recon.layout(capture)
    trees = []
    for t in _indexed([dict(t) for t in lay["trees"]]):
        k = t["index"]
        if not t.get("traced"):
            log.warning("%s tree %2d at x=%.2f: no initial simulated tree; left out of the scene", row, k, t["x_m"])
            continue
        name = f"initial_{k:02d}"
        link_variant(row, t["tree_dir"], name)
        trees.append({"index": k, "id": t["id"], "x_m": t["x_m"], "y_m": t["y_m"], "height_m": t["height_m"], "yaw_deg": 0.0,
                      "variant": name, "variant_dir": t["tree_dir"], "tree": t["tree"],
                      "source_tree": str(Path(t["tree_dir"]) / "tree_skeleton.json"),      # the tree as traced, before the completion bridged its free pieces
                      "twin": True, "mode": "initial",
                      "num_branches": t.get("num_branches"), "completion": t.get("completion"), "generator": t.get("generator"),
                      "target": {"branch_count": t["branch_count"], "canopy_radius_m": t["canopy_radius_m"],
                                   "width_across_m": t["width_across_m"], "lean_deg": t["lean_deg"]}})
    out = {"row": row, "capture": capture, "source": "initial", "trees": trees, "variants_root": str(variants_root(row))}
    (config.row_dir(row) / "trees").mkdir(exist_ok=True)
    (config.row_dir(row) / "trees" / "initial.json").write_text(json.dumps(out, indent=1))
    log.info("%s: %d initial simulated trees in the list (%d of the layout)", row, len(trees), len(lay["trees"]))
    return out


def load_fit(row: str, source: str = "initial") -> dict:
    """The row's tree list ``trees/<source>.json`` (``initial``, ``grown_t<t>``)."""
    return json.loads((config.row_dir(row) / "trees" / f"{source}.json").read_text())


def ensure_articulated(row: str) -> int:
    """Build the physics asset of every initial simulated tree that lacks one (``tree_articulated.usd`` beside its mesh).
    Existing assets are kept."""
    n = 0
    for t in load_fit(row)["trees"]:
        d = Path(t["variant_dir"])
        if not (d / "tree_articulated.usd").exists():
            from ltreesim.tools.tree_mesh import mesh_tree
            mesh_tree(t["tree"], d, articulated=True)
        n += (d / "tree_articulated.usd").exists()
    log.info("%s: %d initial simulated trees carry a physics asset", row, n)
    return n



