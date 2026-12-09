"""The initial simulated trees of a capture: the initial axial trees of the paper.

They are built while the foreground agent decides the layout. First come the cameras in the row frame
(``recon/cameras.json``) and the fused cloud projected into them (``recon/depth_pc_fs/``). Then every tree column of
the layout gets its skeleton (``skeleton``) and its completion (``complete``) in ``recon/trees/col_<id>/``:
``tree.json``, ``tree.usd``, ``meta.json`` and the skeleton files. A tree is rebuilt when its cell changed (its position,
its neighbours, the scale, the trellis or its target height) or when the build is forced.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from argo import cameras, config, evaluate, treefile

from reasoning.foreground import complete, skeleton, trellis

log = logging.getLogger("argo.treebuild")

SCALE_TOL = 0.005   #: the scale may drift this much (relative) before the cameras, projections and trees are rebuilt
CELL_TOL_M = 0.03   #: a tree's cell (foot, neighbours' midpoints) may move this much before the tree is rebuilt


def views(capture: str, st: dict, dec: dict, force: bool = False) -> list:
    """Frame and rectified cameras in the row frame of the current scale (the cloud's own origin) and the cloud's
    projections into them. Returns the cameras."""
    config.setup_reconstruction()
    from reconstruction import layout
    layout.write_frame(st, dec["scale"], dec["scale_source"], x0_u=0.0)
    cams = cameras.cameras_in_scene(capture, np.zeros(3))
    (config.recon_dir(capture) / "cameras.json").write_text(json.dumps({"capture": capture, "shift": [0.0, 0.0, 0.0], "cameras": cams}, indent=1))
    evaluate.project_cloud(capture, layout.metric_points(st, dec["scale"]), cams, force=force)
    return cams


def _trellis_key(lay: dict) -> str:
    """The trellis of a layout as a short digest: posts and anchors (ends, radius), wires and the pipe, to the centimetre."""
    import hashlib
    r = lambda v: [round(float(x), 2) for x in v]
    parts = [[r(p["base"]), r(p["top"]), round(float(p["radius_m"]), 3)] for p in lay["posts"] + lay.get("anchors", [])]
    parts += [round(float(w["z_m"]), 2) for w in lay.get("wires", [])] + [round(float(lay["pipe"]["z_m"]), 2) if lay.get("pipe") else None]
    return hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:12]


def _cell(trees: list, j: int) -> tuple:
    xs = [t["x_m"] for t in trees]
    lo = 0.5 * (xs[j - 1] + xs[j]) if j > 0 else xs[j] - 0.8
    hi = 0.5 * (xs[j + 1] + xs[j]) if j + 1 < len(xs) else xs[j] + 0.8
    return round(xs[j], 3), round(trees[j]["y_m"], 3), round(lo, 3), round(hi, 3)


def generator_info(tree: treefile.Tree) -> dict:
    """What the L-TreeSim generator would need to grow a tree like this one: height, primaries, levels, branch lengths."""
    woody = tree.woody()
    lengths = {}
    for k in woody:
        if k == 0 or tree.level(k) < 1:
            continue
        P = tree.pts(k)
        lengths.setdefault(tree.level(k), []).append(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))
    top = float(tree.pts(0)[:, 2].max())
    primaries = len(lengths.get(1, []))
    return {"mature_height_m": round(top, 3), "branches_per_tree": [primaries, primaries], "child_levels": int(max(lengths) if lengths else 0),
            "branch_length_m": {str(l): [round(float(np.median(v)), 3), round(float(np.max(v)), 3)] for l, v in sorted(lengths.items())},
            "trunk_radius_m": round(float(tree.r(0)[0]), 4)}


def build(capture: str, st: dict, dec: dict, lay: dict, cams: list, force: bool = False) -> dict:
    """Skeleton and completed tree of every tree of the layout ``lay`` (the agent's current decisions, row frame of the
    cloud's origin). Returns ``{column id: info}`` with the tree's files and statistics (None where no tree could be traced)."""
    config.setup_reconstruction()
    from reconstruction import layout
    s = dec["scale"]
    P, C = layout.metric_points(st, s), st["C"]
    drop = trellis.exclusion_mask(P, lay, spare_crossings=True) | (P[:, 2] < skeleton.MIN_Z_M)
    for seg in lay["posts"] + lay.get("anchors", []):     # the trellis's hard cores
        a, b = np.asarray(seg["base"], float), np.asarray(seg["top"], float); d = b - a
        t = np.clip(((P - a) @ d) / max(float(d @ d), 1e-9), -0.05, 1.05)
        drop |= np.linalg.norm(P - (a + t[:, None] * d), axis=1) < seg["radius_m"] + 0.05
    Pk, Ck = P[~drop], C[~drop]
    trees = sorted([dict(t, index=t["id"]) for t in lay["trees"]], key=lambda t: t["x_m"])
    trellis_key = _trellis_key(lay)      # the points a tree is traced from depend on the trellis taken out of the cloud
    cache, out, pending = {}, {}, []
    root = config.recon_dir(capture) / "trees"
    for j, t in enumerate(trees):               # 1. the skeletons (a tree whose cell did not change keeps its files)
        k = t["id"]
        d = root / f"col_{k}"
        cell = {"cell": list(_cell(trees, j)), "scale": round(s, 5), "trellis": trellis_key, "target_top_m": round(float(t["height_m"]), 3)}
        stamp = d / "cell.json"
        if not force and stamp.exists() and (d / treefile.TREE_FILENAME).exists():
            rec = json.loads(stamp.read_text())
            if (rec.get("scale") == cell["scale"] and rec.get("trellis") == trellis_key and rec.get("target_top_m") == cell["target_top_m"]
                    and len(rec.get("cell", [])) == 4) and all(abs(a - b) < CELL_TOL_M for a, b in zip(rec["cell"], cell["cell"])):
                out[k] = rec.get("info")
                continue
        stats = skeleton.build_tree(k, t, trees, Pk, Ck, cams, cache, d, log_name=capture)
        if stats is None:               # too few points, or no trunk chain: the column has no initial simulated tree
            out[k] = None
            d.mkdir(parents=True, exist_ok=True)
            for f in d.iterdir():
                if f.name != "cell.json":
                    f.unlink()
            stamp.write_text(json.dumps(dict(cell, info=None)))
            log.info("%s tree %2d at x=%.2f: no skeleton traced", capture, k, t["x_m"])
            continue
        pending.append((k, t, d, cell, stats))
    read = [v["skeleton"]["trunk_radius_m"] for v in out.values() if v and v["skeleton"].get("trunk_radius_m")]
    read += [st["trunk_radius_m"] for _, _, _, _, st in pending if st["trunk_radius_m"]]
    row_median = float(np.median(read)) if read else None
    for k, t, d, cell, stats in pending:        # 2. the completions: every radius follows from the trunk's
        r_trunk, source = stats["trunk_radius_m"], "cloud width"
        if r_trunk is None:
            if row_median is None:
                raise RuntimeError(f"{capture}: no trunk's width could be read in the cloud, so no tree can be sized")
            r_trunk, source = row_median, "row median"
            log.warning("%s tree %2d at x=%.2f: trunk width not read; the row's median %.1f cm stands in", capture, k, t["x_m"], 100 * r_trunk)
        target_top = stats.get("target_top_m")     # the lowest of the cell's top, the top on the trunk's line and the photographs' (``skeleton.leader_limit``)
        meta = complete.complete_tree(d / "tree_skeleton.json", d, target_top_m=t["height_m"] if target_top is None else target_top, trunk_radius_m=r_trunk)
        tree = treefile.Tree.load(d / treefile.TREE_FILENAME)
        info = {"tree_dir": str(d), "tree": str(d / treefile.TREE_FILENAME), "tree_usd": str(d / "tree.usd"),
                "top_m": float(meta["top_m"] if "top_m" in meta else meta["z_range"][1]), "num_branches": meta["num_branches"],
                "skeleton": stats, "trunk_radius": {"m": round(r_trunk, 4), "source": source},
                "completion": {k2: meta[k2] for k2 in ("free", "bridged", "bridge_m", "dropped", "dropped_m", "max_level", "leader_added_m", "leader_short_m") if k2 in meta},
                "generator": generator_info(tree)}
        log.info("%s tree %2d: completed, %d branches (%d bridged, %d free pieces dropped, depth %d, leader +%.2f m), top %.2f m, trunk radius %.1f cm (%s)", capture, k,
                 meta["num_branches"], meta["bridged"], meta.get("dropped", 0), meta["max_level"], meta.get("leader_added_m", 0.0), info["top_m"], 100 * r_trunk, source)
        (d / "cell.json").write_text(json.dumps(dict(cell, info=info)))
        out[k] = info
    n = sum(1 for v in out.values() if v)
    log.info("%s: %d / %d trees traced", capture, n, len(trees))
    for d in root.glob("col_*"):      # folders of columns that are not trees in this layout
        if int(d.name[4:]) not in out:
            for f in d.iterdir():
                f.unlink()
            d.rmdir()
    return out


def final_cameras(capture: str) -> list:
    """The cameras in the final row frame (first tree at x = 0), written after ``frame.json`` is final."""
    cams = cameras.cameras_in_scene(capture, np.zeros(3))
    (config.recon_dir(capture) / "cameras.json").write_text(json.dumps({"capture": capture, "shift": [0.0, 0.0, 0.0], "cameras": cams}, indent=1))
    return cams


def remove(capture: str) -> None:
    """Delete every built tree (a forced rebuild)."""
    root = config.recon_dir(capture) / "trees"
    if root.exists():
        for d in root.glob("col_*"):
            for f in d.iterdir():
                f.unlink()
            d.rmdir()


