#!/usr/bin/env python
"""Mesh a tree file and, with ``--articulated``, build its physics asset.

    python ltreesim/tools/tree_mesh.py tree.json out_dir [--articulated | --articulated-only] [--bark-texture bark.jpg]

Writes ``tree.usd`` (Z up, metres, default prim ``/tree``), a copy of ``tree.json``, ``meta.json`` and, when asked,
``tree_articulated.usd`` (the physics model: a PhysX articulation of capsule links with the mesh riding on them).
``--articulated-only`` builds only the physics asset, on the ``tree.usd`` already in ``out_dir``.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ltreesim.assets import OrganAssets  # noqa: E402
from ltreesim.generator import branches_per_level, write_tree_usd  # noqa: E402
from ltreesim.tree import TREE_FILENAME, Tree, summary  # noqa: E402


def mesh_tree(tree, out_dir, bark_texture=None, articulated: bool = False, articulated_only: bool = False) -> dict:
    """Mesh ``tree`` (a tree file) into ``out_dir/tree.usd`` with a copy of the file and ``meta.json``. ``articulated`` also builds
    ``tree_articulated.usd``. ``articulated_only`` builds only that, on the existing ``tree.usd`` (a grown step's mesh carries its
    leaves, flowers and apples and is never rewritten). Returns a summary."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = Path(tree).resolve()
    tree = Tree.load(src)
    problems = tree.validate()
    if problems:
        raise ValueError("invalid tree: " + "; ".join(problems[:5]))
    if src != out / TREE_FILENAME:
        shutil.copyfile(src, out / TREE_FILENAME)
    assets = OrganAssets.from_settings(None, out, bark=bark_texture)
    if articulated_only:
        from ltreesim.articulated import export_articulated_usd
        from ltreesim.leaves import Leaves
        if not (out / "tree.usd").exists():
            raise FileNotFoundError(f"{out / 'tree.usd'} is missing; mesh the tree first")
        art = export_articulated_usd(out / TREE_FILENAME, out / "tree_articulated.usd", options=True, mesh_path=out / "tree.usd", leaves=Leaves(show=True), assets=assets)
        return {"dir": str(out), "articulated": True, "links": art.get("links")}
    mesh = write_tree_usd(out / "tree.usd", tree, assets=assets)
    s = summary(tree)
    meta = {"source": {"tree": str(src)}, "extents": mesh["extents"], "z_range": mesh["z_range"],
            "face_counts": {"wood": mesh["faces"]}, "num_branches": s["present"].get("trunk", 0) + s["present"].get("branch", 0),
            "branches_per_level": branches_per_level(tree)}
    if articulated:
        from ltreesim.articulated import export_articulated_usd
        meta["articulated"] = export_articulated_usd(out / TREE_FILENAME, out / "tree_articulated.usd", options=True,
                                                     mesh_path=out / "tree.usd", assets=assets)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"dir": str(out), "tree_usd": str(out / "tree.usd"), "faces": mesh["faces"], "articulated": bool(articulated)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("out_dir")
    ap.add_argument("--bark-texture", default=None, help="seamless image wrapped around every trunk and branch")
    ap.add_argument("--articulated", action="store_true")
    ap.add_argument("--articulated-only", action="store_true", help="build the physics asset on the existing tree.usd, which is left as it is")
    args = ap.parse_args()
    try:
        print(json.dumps(mesh_tree(args.tree, args.out_dir, args.bark_texture, args.articulated, args.articulated_only)))
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
