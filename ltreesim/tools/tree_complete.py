#!/usr/bin/env python
"""Complete an initial simulated tree (``ltreesim.traced``) and mesh it.

    python ltreesim/tools/tree_complete.py tree.json out_dir [--target-top 3.1] [--trunk-radius 0.024]
        [--bark-texture bark.jpg] [--no-attach] [--no-allometry]

Before the free pieces are attached, the leader is extended towards ``--target-top`` by at most 0.30 m
(``traced.LEADER_MAX_M``), so a trunk that would need more stays below the target. The pipe model is anchored to the
trunk's base radius (``--trunk-radius``, default the first radius of the trunk in ``tree.json``).
Writes ``tree.json``, ``tree.usd`` and ``meta.json`` to ``out_dir`` and prints the counts as JSON.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ltreesim.assets import OrganAssets  # noqa: E402
from ltreesim.generator import write_tree_usd  # noqa: E402
from ltreesim.traced import complete_traced  # noqa: E402
from ltreesim.tree import TREE_FILENAME, Tree, bridged, summary  # noqa: E402


def complete(tree, out_dir, bark_texture=None, target_top=None, attach: bool = True, allometry: bool = True, trunk_radius=None) -> dict:
    """Complete the skeleton tree file ``tree`` and mesh it into ``out_dir`` (``tree.json``, ``tree.usd``, ``meta.json``). Returns the counts."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    before = Tree.load(Path(tree).resolve())
    completed = before.copy()
    report = complete_traced(completed, target_top_m=target_top, attach=attach, allometry=allometry, base_radius=trunk_radius)
    problems = completed.validate()
    if problems:
        raise ValueError("invalid tree after completion: " + "; ".join(problems[:5]))
    completed.save(out / TREE_FILENAME)
    assets = OrganAssets.from_settings(None, out, bark=bark_texture)
    mesh = write_tree_usd(out / "tree.usd", completed, assets=assets)
    s = summary(completed)
    br = bridged(before, completed)
    counts = {"num_branches": s["present"].get("trunk", 0) + s["present"].get("branch", 0), "bridged": len(br),
              "bridge_m": round(sum(br.values()), 3), "free": s["unattached"], "dropped": len(report["dropped"]),
              "dropped_m": round(sum(q["length_m"] for q in report["dropped"]), 3), "max_level": s["max_level"],
              "leader_added_m": round(report["leader_added_m"], 3), "leader_short_m": round(report["leader_short_m"], 3), "top_m": s["top_m"],
              "trunk_radius_m": round(float(completed.r(0)[0]), 4)}
    meta = {"source": {"generator": "ltreesim-traced", "input": str(Path(tree).resolve()), "target_top_m": target_top,
                       "attach": attach, "allometry": allometry, "attached": report["attached"], "dropped": report["dropped"]},
            "extents": mesh["extents"], "z_range": mesh["z_range"], "face_counts": {"wood": mesh["faces"]}, **counts}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"dir": str(out), "faces": mesh["faces"], **counts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("out_dir")
    ap.add_argument("--bark-texture", default=None, help="seamless image wrapped around every trunk and branch")
    ap.add_argument("--target-top", type=float, default=None, help="the fitted tree height: the limit the leader is extended towards, by at most 0.30 m")
    ap.add_argument("--trunk-radius", type=float, default=None, help="the trunk's measured base radius [m] the pipe model is anchored to")
    ap.add_argument("--no-attach", action="store_true")
    ap.add_argument("--no-allometry", action="store_true")
    a = ap.parse_args()
    try:
        print(json.dumps(complete(a.tree, a.out_dir, a.bark_texture, a.target_top, not a.no_attach, not a.no_allometry, a.trunk_radius)))
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
