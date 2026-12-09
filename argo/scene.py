"""The scene S = (trees, foreground infrastructure, background, appearance).

``build_layout`` writes ``layout.json`` (the trees with their variants, the trellis, the background rows, the background
record and the foreground materials) and ``cameras.json``. ``compose`` builds ``scene.json`` and ``scene.usd`` from them
through ``scenesim.scene_compose``.
"""

from __future__ import annotations

import json
import re
import logging
from pathlib import Path

import numpy as np

from reasoning.background import measure as background_mod

from argo import cameras, config, treefit

from reconstruction import recon

log = logging.getLogger("argo.scene")


def refined_variants(row: str, refine_tag: str = "") -> dict:
    """``tree index -> variant name`` of the trees the refinement ``refine_tag`` accepted (``trees/refine<tag>.json``), each
    with its meshed variant. Raises an error when that refinement has not run, because a scene of refined trees needs it."""
    from refinement import refine
    rec_path = refine.record_path(row, refine_tag)
    if not rec_path.exists():
        raise FileNotFoundError(f"{row}: no refinement {refine_tag or '(main)'} ({rec_path.name}); run `refine"
                                f"{' --refine-tag ' + refine_tag if refine_tag else ''}` first")
    out = {}
    for t in json.loads(rec_path.read_text())["trees"]:
        if not t.get("accepted"):
            continue
        name = f"{refine.variant_prefix(refine_tag)}_{t['index']:02d}"
        if not (treefit.variants_root(row) / name / "tree.usd").exists():
            raise FileNotFoundError(f"{row}: refined tree {t['index']} is accepted in {rec_path.name} but its variant {name} is missing")
        out[t["index"]] = name
    return out


def post_height(row: str) -> float:
    """Every post's height above the ground: the metric reference of the input (``inputs.toml``, default ``POST_HEIGHT_M``)."""
    return float(config.ROWS[row]["post_height_m"])


def trellis_objects(info: dict, x_lo: float, x_hi: float, x_shift: float = 0.0, y_shift: float = 0.0) -> list:
    """The working row's trellis from the layout ``info`` as scene objects: leaning anchors, posts, the wires the foreground
    agent kept and the pipe. Shared by the scene and the row-frame layout."""
    objects = []
    for a in info.get("anchors", []):
        objects.append({"kind": "pole", "row": 0, "x": a["base"][0] + x_shift, "y": a["base"][1] + y_shift, "z": 0.0, "anchor": True,
                        "direction": a["direction"], "length": a["length_m"], "tilt_deg": a["tilt_deg"]})
    for p in info["posts"]:
        objects.append({"kind": "pole", "row": 0, "x": p["base"][0] + x_shift, "y": p["base"][1] + y_shift, "z": 0.0})
    for w in info["wires"]:
        objects.append({"kind": "wire", "row": 0, "x": 0.5 * (x_lo + x_hi), "y": y_shift, "z": w["z_m"], "length": x_hi - x_lo})
    if info.get("pipe"):
        objects.append({"kind": "wire", "row": 0, "x": 0.5 * (x_lo + x_hi), "y": y_shift, "z": info["pipe"]["z_m"], "length": x_hi - x_lo,
                        "radius": info["pipe"]["radius_m"], "pipe": True})
    return objects


def resolve_trees(trees: str, refine_tag: str = "") -> tuple[str, bool]:
    """``--trees`` -> (the tree list ``trees/<list>.json``, whether refined variants replace its trees). ``initial`` names
    the initial simulated trees and ``t0`` the refined dormant trees, where every case starts. ``t<t>`` names a later time
    step of the growth from the refinement ``refine_tag`` (``grown<tag>_t<t>``): t1 bud break, t2 bloom, t3 harvest, t4
    dormant again, or any fraction between. Such a list's own name is accepted too."""
    if trees == "initial":
        return "initial", False
    if trees == "t0":
        return "initial", True
    m = re.fullmatch(r"t(\d+(?:\.\d+)?)", trees)
    if m:
        return f"grown{refine_tag}_t{float(m.group(1)):g}", True
    if re.fullmatch(r"grown\w*_t\d+(\.\d+)?", trees):
        return trees, True
    raise ValueError(f"unknown trees {trees!r}: initial, t0 (refined), t<t> (grown) or a grown list's name")


SCENE_RE = re.compile(r"^(?P<trees>initial|t\d+(?:\.\d+)?|grown\w*?_t\d+(?:\.\d+)?)(?:-(?P<tag>[A-Za-z0-9]+))?_(?P<background>[A-Za-z0-9_]+?)(?P<art>_articulated)?$")


def parse_name(scene: str) -> tuple[str, str, bool, str]:
    """A scene name -> (trees, background, articulated, refine tag). It is the inverse of ``config.scene_name``."""
    m = SCENE_RE.match(scene)
    if not m:
        raise ValueError(f"a scene is named <trees>[-<tag>]_<background>[_articulated], not {scene!r}")
    return m["trees"], config.check_background_name(m["background"]), bool(m["art"]), f"_{m['tag']}" if m["tag"] else ""


def background_for(row: str, trees: str = "t0", choice: str = "auto", refine_tag: str = "") -> tuple[str, str | None]:
    """The background record a scene of ``trees`` stands on and, for a season, the request that makes it. ``choice`` names
    a record, or is ``plain`` for a grey ground under Isaac Sim's default lights. ``auto`` means the default background
    (reasoned from the images, or ``plain`` when there is none), or the season's generative background for trees grown to
    a stage of the season (``reasoning.background.generative.SEASONS``)."""
    from reasoning.background import generative
    if choice != "auto":            # a named record, or plain
        return choice, None
    source, _ = resolve_trees(trees, refine_tag)
    stage = treefit.load_fit(row, source).get("stage_name") if source.startswith("grown") else None
    if stage in generative.SEASONS:
        name, request = generative.SEASONS[stage]
        return name, request
    return (config.DEFAULT if background_mod.load(row) else config.PLAIN), None


def make(row: str, trees: str = "t0", background: str = "auto", refine_tag: str = "", n_background: int = 3,
         attempts: int = 2, model: str | None = None, force: bool = False) -> str:
    """Build and compose the static scene of ``trees`` on ``background`` (``background_for``). The background agent makes
    the season's generative background when it is missing. ``physics`` makes the articulated copy. Returns the scene's name."""
    from reasoning.background import generative
    config.check_refine_tag(refine_tag)
    bg_name, request = background_for(row, trees, background, refine_tag)
    if request and (force or background_mod.load(row, bg_name) is None):      # previewed on the very trees of this scene (a bloom request shows bloom)
        generative.run(row, bg_name, request, attempts=attempts, model=model or generative.vlm.DEFAULT_MODEL, trees=trees, refine_tag=refine_tag)
    layout = build_layout(row, trees=trees, background=bg_name, n_background=n_background, refine_tag=refine_tag)
    if bg_name not in (config.PLAIN, config.DEFAULT) and not layout["foreground"].get("tuned"):
        log.warning("%s: scene %s stands on the generated background %r with untuned materials: the bark at unit gain, the posts with the library's wood. "
                    "Run `background` (default mode) and `tune` first to tune them against the photographs; appearance.json then serves this scene too",
                    row, layout["scene"], bg_name)
    compose(row, layout["scene"])
    return layout["scene"]


def build_layout(row: str, trees: str = "t0", background: str = config.DEFAULT, articulated: bool = False, n_background: int = 3,
                 seed: int = 0, refine_tag: str = "", name: str | None = None, out_dir: Path | None = None) -> dict:
    """The scene ``<trees>_<background>``. It holds the working row from the tree list that ``trees`` names
    (``resolve_trees``), the trellis from the layout, background copies of the row (the list's own trees, shuffled), the
    cameras and the background record ``background``. That record is a name under ``background/``, or ``plain`` for a grey
    ground under Isaac Sim's default lights. The scene is written to ``scenes/<scene>/`` and the layout is returned."""
    source, refined = resolve_trees(trees, refine_tag)
    trees_name = trees
    name = name or config.scene_name(trees_name, background, articulated, refine_tag)
    bg_rec = None
    if background != config.PLAIN:
        bg_rec = background_mod.load(row, background)
        if bg_rec is None:
            raise FileNotFoundError(f"{row}: no background record {background!r} (background/{background}.json); run the background stage")
    capture = config.fit_capture(row)
    info = recon.layout(capture)
    fit = treefit.load_fit(row, source)
    use_refined = refined_variants(row, refine_tag) if refined and not fit.get("refined_in_place") else {}
    rng = np.random.default_rng(seed)
    trees = fit["trees"]
    xs = np.array([t["x_m"] for t in trees])
    spacing = float(info.get("row_spacing_m") or 4.8)
    x_shift = -0.5 * (xs.min() + xs.max())
    y_shift = -0.5 * n_background * spacing
    shift = np.array([x_shift, y_shift, 0.0])
    objects = []
    for t in trees:
        k = t["index"]  # the tree index, not the list position: an untraced tree is left out of the list
        objects.append({"kind": "tree", "row": 0, "x": t["x_m"] + x_shift, "y": t["y_m"] + y_shift, "z": 0.0, "yaw": t["yaw_deg"],
                        "variant": use_refined.get(k, t["variant"]), "height_m": t["height_m"], "tree_index": k,
                        "refined": k in use_refined})
    x_lo, x_hi = xs.min() - 1.0 + x_shift, xs.max() + 1.0 + x_shift
    posts = info["posts"]
    wires = [w["z_m"] for w in info["wires"]]
    objects += trellis_objects(info, x_lo, x_hi, x_shift, y_shift)
    variants = [(t["variant"], t["yaw_deg"], t["height_m"]) for t in trees]  # background rows use the list's own variants, never the refined ones
    for r in range(1, n_background + 1):
        yb = y_shift + r * spacing
        order = rng.permutation(len(variants))
        for k, t in enumerate(trees):
            v, yaw, h = variants[order[k]]
            objects.append({"kind": "tree", "row": r, "x": t["x_m"] + x_shift + rng.uniform(-0.12, 0.12), "y": yb + rng.uniform(-0.08, 0.08),
                            "z": 0.0, "yaw": float(rng.uniform(0, 360)), "variant": v, "height_m": h})
        for p in posts:
            objects.append({"kind": "pole", "row": r, "x": p["base"][0] + x_shift, "y": yb, "z": 0.0})
        for wz in wires:
            objects.append({"kind": "wire", "row": r, "x": 0.5 * (x_lo + x_hi), "y": yb, "z": wz, "length": x_hi - x_lo})
    length = xs.max() - xs.min()
    layout = {"row": row, "capture": capture, "scene": name, "scene_id": f"argo_{row}", "shift": shift.tolist(), "source": source,
              "field_size": [round(length + 12.0, 1), round((n_background + 1) * spacing + 12.0, 1)],
              "row_spacing_m": spacing, "n_background": n_background, "wire_heights_m": wires,
              "post_height_m": post_height(row), "post_diameter_m": config.POST_DIAMETER_M, "wire_radius_m": config.WIRE_RADIUS_M,
              "trees_root": str(treefit.variants_root(row)), "articulated": bool(articulated),
              "objects": objects, "rows": [{"index": r, "y": y_shift + r * spacing, "x_start": x_lo, "x_end": x_hi} for r in range(n_background + 1)],
              "n_refined": len(use_refined),
              "build": {"trees": trees_name, "background": background, "articulated": articulated, "n_background": n_background, "seed": seed,
                        "refine_tag": refine_tag},
              "background": bg_rec,                                   # terrain, ground materials, sky and sun (``background`` stage), or None
              "foreground": background_mod.load_appearance(row),      # bark and post materials (``tune``)
              "infrastructure": {"n_posts": len(posts), "n_anchors": len(info.get("anchors", [])), "pipe": bool(info.get("pipe"))}}
    out = out_dir or config.scene_dir(row, name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "layout.json").write_text(json.dumps(layout, indent=1))
    cams = cameras.cameras_in_scene(capture, shift)
    cams += cameras.overview_cameras(layout)
    (out / "cameras.json").write_text(json.dumps({"row": row, "shift": shift.tolist(), "cameras": cams}, indent=1))
    log.info("%s: scene %s: %d trees (%d refined), %d posts, %d wires over %d rows; %d cameras", row, name,
             sum(o["kind"] == "tree" for o in objects), len(use_refined), sum(o["kind"] == "pole" for o in objects),
             sum(o["kind"] == "wire" for o in objects), n_background + 1, len(cams))
    return layout


def row_layout(row: str) -> dict:
    """The working row in the row frame as a minimal scene layout (shift zero, its trellis as in the scene), for the
    stages that run before a scene exists (the layer maps, the background measurement)."""
    info = recon.layout(config.fit_capture(row))
    xs = [t["x_m"] for t in info["trees"]] or [0.0]
    x_lo, x_hi = min(xs) - 1.0, max(xs) + 1.0
    return {"row": row, "shift": [0.0, 0.0, 0.0], "objects": trellis_objects(info, x_lo, x_hi), "rows": [{"index": 0, "y": 0.0, "x_start": x_lo, "x_end": x_hi}],
            "post_height_m": post_height(row), "post_diameter_m": config.POST_DIAMETER_M,
            "wire_radius_m": config.WIRE_RADIUS_M, "row_spacing_m": info.get("row_spacing_m")}


def compose(row: str, scene: str = config.FINAL_SCENE, out_dir: Path | None = None) -> Path:
    """``scene.json`` and ``scene.usd`` of ``scenes/<scene>/`` through ``scenesim.scene_compose.compose`` (in this process)."""
    from scenesim import scene_compose
    out = out_dir or config.scene_dir(row, scene)
    log.info("composing %s", out)
    summary = scene_compose.compose(out / "layout.json", out)
    if summary["missing_variants"]:     # the builder would stand another tree in their place: never in an ARGO scene
        raise FileNotFoundError(f"{row}: {len(summary['missing_variants'])} tree variants missing from scene {out.name}: {summary['missing_variants'][:5]}")
    return out / "scene.usd"
