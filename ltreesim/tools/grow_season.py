#!/usr/bin/env python
"""Grow a dormant tree file through seasons with the growth model.

    python ltreesim/tools/grow_season.py tree.json out_dir [--settings ltreesim/growth.jsonc] [--seasons 1] [--tree-age 5]
        [--crop-load 120] [--seed 0] [--interpolate 0.1] [--at 2 2.5] [--buds-per-cm 0.3 0.2 0.1]
        [--static] [--leaves] [--articulated]
        [--apple-asset apple.usd] [--flower-asset flower.usd] [--bark-texture bark.jpg]

Builds every key tree and the interpolated trees between them. Writes ``out_dir/t<t>/tree.json`` per step, or only at
the times of ``--at`` (with ``--static`` / ``--articulated`` the meshes and the physics asset beside it),
``events.json`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ltreesim.assets import OrganAssets  # noqa: E402
from ltreesim.calendar import Calendar  # noqa: E402
from ltreesim.growth import BUD_END, BUD_START, BUDS_PER_CM, GrowthSettings, advance, finalize  # noqa: E402
from ltreesim.interpolate import interpolate  # noqa: E402
from ltreesim.request import parse  # noqa: E402
from ltreesim.tree import STEPS_PER_SEASON, TREE_FILENAME, Tree, events, is_key, summary  # noqa: E402


def load_settings(path) -> dict:
    return parse(Path(path).read_text(), str(path))


def run(argv=None) -> dict:
    """Grow the tree of the command line ``argv`` (``main``'s options) and write the outputs. Returns the output folder,
    the numbers of key and written trees and the last key tree's state."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree")
    ap.add_argument("out_dir")
    ap.add_argument("--settings", default=str(Path(__file__).resolve().parents[1] / "growth.jsonc"))
    ap.add_argument("--seasons", type=int, default=None)
    ap.add_argument("--tree-age", type=int, default=None)
    ap.add_argument("--crop-load", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--interpolate", type=float, default=None, help="t step of the derived trees (0 = key trees only)")
    ap.add_argument("--at", type=float, nargs="+", default=None, help="write only the trees at these times (the key trees up to the last are still grown)")
    ap.add_argument("--buds-per-cm", type=float, nargs=3, default=BUDS_PER_CM, help="bud placement on a tree without buds")
    ap.add_argument("--static", action="store_true", help="write tree.usd for every tree")
    ap.add_argument("--leaves", action="store_true", help="draw the leaves of the buds into tree.usd (size by the stage)")
    ap.add_argument("--articulated", action="store_true", help="write tree_articulated.usd for every tree (implies --static)")
    ap.add_argument("--apple-asset", default=None, help="USD file referenced per fruit (Z up, stem at the top)")
    ap.add_argument("--flower-asset", default=None, help="USD file referenced per flower (Z up, head above the origin)")
    ap.add_argument("--bark-texture", default=None, help="seamless image wrapped around every trunk and branch")
    a = ap.parse_args(argv)

    cfg = load_settings(a.settings)
    seasons = a.seasons if a.seasons is not None else int(cfg.get("seasons", 1))
    if a.at:
        seasons = max(seasons, int(np.ceil(max(a.at) / STEPS_PER_SEASON)) or 1)
    settings = GrowthSettings(tree_age=a.tree_age if a.tree_age is not None else int(cfg.get("tree_age", 5)),
                              target_crop_load=a.crop_load if a.crop_load is not None else cfg.get("target_crop_load"),
                              seed=a.seed if a.seed is not None else int(cfg.get("seed", 0)))
    settings.validate()
    step = a.interpolate if a.interpolate is not None else float(cfg.get("interpolate", 0.1))
    a.assets = assets = OrganAssets.from_settings(cfg.get("assets"), Path(a.settings).resolve().parent,
                                                  apple=a.apple_asset, flower=a.flower_asset, bark=a.bark_texture)
    cal_cfg = cfg.get("calendar") or {}
    tree = Tree.load(a.tree)
    if tree.t is None:
        tree = finalize(tree, 0.0)
    elif not (is_key(tree.t) and tree.key and int(tree.t) % STEPS_PER_SEASON == 0):
        raise ValueError("the input must be a dormant key tree (t a multiple of 4) or an unfinished reconstruction")
    if not tree.of_type("bud"):
        from ltreesim.generator import place_buds
        n = place_buds(tree, a.buds_per_cm, BUD_START, BUD_END)
        for b in tree.of_type("bud"):
            tree[b]["born_at"] = tree.t
        print(f"[grow] placed {n} buds", file=sys.stderr)
    first_season = tree.season
    total_seasons = first_season - 1 + seasons
    if "degree_days" in cal_cfg:
        import csv
        rows = list(csv.DictReader(open(cal_cfg["degree_days"]["file"])))
        cal = Calendar.from_degree_days([float(r["tmax_f"]) for r in rows], [float(r["tmin_f"]) for r in rows],
                                        seasons=total_seasons)
    else:
        cal = Calendar(seasons=total_seasons, season_days=tuple(cal_cfg.get("season_days", Calendar.season_days)))
    tree.day = cal.day(tree.t)

    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    keys = [tree]
    for _ in range(STEPS_PER_SEASON * seasons):
        keys.append(advance(keys[-1], settings, cal))
    written = []
    if a.at:
        for t_ in sorted(set(float(x) for x in a.at)):
            k0 = int(np.floor(t_ + 1e-9)) - int(keys[0].t)
            if k0 < 0 or k0 >= len(keys):
                raise ValueError(f"t={t_:g} is outside the grown seasons")
            alpha = t_ - np.floor(t_ + 1e-9)
            written.append(_write(out, keys[k0] if alpha < 1e-9 else interpolate(keys[k0], keys[k0 + 1], float(alpha), cal), a))
    else:
        for i, k in enumerate(keys):
            written.append(_write(out, k, a))
            if step > 0 and i + 1 < len(keys):
                for alpha in np.arange(step, 1.0 - 1e-9, step):
                    written.append(_write(out, interpolate(k, keys[i + 1], float(alpha), cal), a))
    log = [{"from": x.t, "to": y.t, "events": events(x, y)} for x, y in zip(keys, keys[1:])]
    (out / "events.json").write_text(json.dumps(log, indent=1))
    (out / "summary.json").write_text(json.dumps({"settings": {"tree_age": settings.tree_age, "target_crop_load": settings.target_crop_load,
                                                               "seed": settings.seed, "seasons": seasons, "interpolate": step,
                                                               "assets": assets.to_dict()},
                                                  "trees": written}, indent=1, default=str))
    return {"out": str(out), "keys": len(keys), "trees": len(written),
            "final": {k: v for k, v in summary(keys[-1]).items() if k in ("t", "season", "stage_name", "present")}}


def main(argv=None):
    try:
        print(json.dumps(run(argv)))
    except ValueError as e:
        raise SystemExit(str(e))


def _write(out: Path, tree: Tree, a) -> dict:
    d = out / f"t{tree.t:g}"
    d.mkdir(parents=True, exist_ok=True)
    tree.save(d / TREE_FILENAME)
    rec = {"t": tree.t, "key": tree.key, "season": tree.season, "stage_name": tree.stage_name, "day": tree.day,
           "dir": str(d), **{k: v for k, v in summary(tree).items() if k in ("present", "organs")}, "ledger": tree.ledger}
    if a.static or a.articulated:
        from ltreesim.fruits import fruit_chains, write_fruit_mesh
        from ltreesim.generator import write_tree_usd
        mesh = write_tree_usd(d / "tree.usd", tree, assets=a.assets)
        rec["wood_faces"] = mesh["faces"]
        if fruit_chains(tree):
            rec["fruit_faces"] = write_fruit_mesh(d / "tree.usd", tree, assets=a.assets)
        if tree.of_type("flower"):
            from ltreesim.flowers import write_flower_mesh
            rec["flower_faces"] = write_flower_mesh(d / "tree.usd", tree, a.assets)
        if a.leaves:
            from ltreesim.leaves import rewrite_static_leaves
            stamp = rewrite_static_leaves(d, show=True)
            rec["leaves"] = stamp["count"] if stamp else 0
    if a.articulated:
        from ltreesim.articulated import export_articulated_usd
        from ltreesim.leaves import Leaves
        art = export_articulated_usd(d / TREE_FILENAME, d / "tree_articulated.usd", options=True, mesh_path=d / "tree.usd",
                                     leaves=Leaves(show=bool(a.leaves)), assets=a.assets)
        rec["links"] = art["links"]
        rec["apples"] = art["organs"]["fruits"]["count"]
    return rec


if __name__ == "__main__":
    main()
