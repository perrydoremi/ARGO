"""The grow stage: every refined dormant tree (``t0``) grown to a time ``t`` by the growth model.

``t`` counts the key stages: 1 bud break, 2 bloom, 3 harvest, 4 dormant again, with any fraction between them.
``trees/variants/grown<tag>_<k>/t<t>/`` holds the tree file and ``tree.usd`` of tree ``k`` (the physics stage adds the
physics asset when it needs one). ``trees/grown<tag>_t<t>.json`` is the list the scene ``t<t>_<background>`` is built
from. The crop is thinned to ``num_apples`` per tree. Fruits set at petal fall, after bloom, so the number is ignored
for ``t`` < 2.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from argo import config, scene, treefile, treefit

log = logging.getLogger("argo.grow")


FRUIT_FROM_T = 2.0          #: the crop load matters only from bloom on, because fruits set at petal fall just after it


def _settings(num_apples) -> dict:
    return {"target_crop_load": num_apples, "flower_asset": str(config.FLOWER_ASSET) if config.FLOWER_ASSET else None,
            "apple_asset": str(config.APPLE_ASSET) if config.APPLE_ASSET else None}


def parse_time(time: str) -> float:
    """``t1.8`` or ``1.8`` -> 1.8."""
    try:
        t = float(str(time).lower().lstrip("t"))
    except ValueError:
        raise ValueError(f"a time is t<t>, such as t2 or t1.8, not {time!r}") from None
    if t < 0:
        raise ValueError("a time is not negative")
    return t


def _current(step_dir: Path, src: Path, settings: dict) -> dict | None:
    """The step's record (``argo.json`` beside it) when it was grown from this source tree with these settings."""
    meta = step_dir / "argo.json"
    if not meta.exists() or not (step_dir / "tree.usd").exists() or meta.stat().st_mtime < src.stat().st_mtime:
        return None
    rec = json.loads(meta.read_text())
    return rec if rec.get("settings") == settings and rec.get("source_tree") == str(src) and "record" in rec else None


def run_grow(src: Path, out: Path, options: list) -> dict:
    """Grow one tree file into ``out`` (``ltreesim.tools.tree_grow.run``, in this process)."""
    from ltreesim.tools import tree_grow
    return tree_grow.run(src, out, options)


def grow_row(row: str, time: str = "t2", num_apples: int | None = None, refine_tag: str = config.REFINE_TAG,
             trees: list | None = None, force: bool = False) -> dict:
    """Grow every tree to ``time``, from its refined variant or else its initial one, and write the list
    ``trees/grown<tag>_t<t>.json``. A step already grown with the same settings is kept. Returns the list's name, the time
    and the number of trees grown now."""
    t = parse_time(time)
    if num_apples is not None and t < FRUIT_FROM_T:
        log.info("%s: --num-apples %s ignored at t=%g: fruits set after bloom (t=2) and are thinned at petal fall", row, num_apples, t)
        num_apples = None
    fit = treefit.load_fit(row, "initial")
    refined = scene.refined_variants(row, refine_tag)
    root = treefit.variants_root(row)
    settings = _settings(num_apples)
    entries, n_grown = [], 0
    for tree in fit["trees"]:
        k = tree["index"]
        if trees is not None and k not in trees:
            continue
        src = root / refined.get(k, tree["variant"]) / treefile.TREE_FILENAME
        if not src.exists():
            log.warning("%s tree %2d: no tree file at %s; skipped", row, k, src)
            continue
        out = root / f"grown{refine_tag}_{k:02d}"
        step_dir = out / f"t{t:g}"
        cached = None if force else _current(step_dir, src, settings)
        if cached is None:
            options = ["--at", f"{t:g}", "--static", "--leaves"]
            if num_apples is not None:
                options += ["--crop-load", str(int(num_apples))]
            run_grow(src, out, options)
            rec = next(r for r in json.loads((out / "summary.json").read_text())["trees"] if abs(float(r["t"]) - t) < 1e-9)
            (step_dir / "argo.json").write_text(json.dumps({"settings": settings, "source_tree": str(src), "t": t, "record": rec}, indent=1))
            n_grown += 1
        else:
            rec = cached["record"]
        entry = dict(tree)
        entry.update({"variant": f"{out.name}/t{t:g}", "variant_dir": str(step_dir), "tree": str(step_dir / treefile.TREE_FILENAME),
                      "source_tree": str(src), "refined": k in refined, "height_m": tree["height_m"],
                      "grown": {"t": t, "key": rec["key"], "season": rec["season"], "stage_name": rec["stage_name"], "day": rec["day"], "present": rec["present"]}})
        entries.append(entry)
    name = f"grown{refine_tag}_t{t:g}"
    path = config.row_dir(row) / "trees" / f"{name}.json"
    processed = {e["index"] for e in entries}
    if trees is not None and path.exists():   # a partial run keeps the other trees' entries
        entries += [e for e in json.loads(path.read_text())["trees"] if e["index"] not in processed]
        entries.sort(key=lambda e: e["index"])
    if not entries:
        raise RuntimeError(f"{row}: no tree to grow")
    out = {"row": row, "capture": fit["capture"], "source": name, "t": t, "stage_name": entries[0]["grown"]["stage_name"], "key": entries[0]["grown"]["key"],
           "refined_in_place": True, "settings": settings, "trees": entries, "variants_root": str(root)}
    path.write_text(json.dumps(out, indent=1))
    present = entries[0]["grown"]["present"]
    log.info("%s: %d trees grown now, %d in the list %s (t=%g, %s, day %s; a tree: %s)", row, n_grown, len(entries), name, t, out["stage_name"],
             entries[0]["grown"]["day"], {k: v for k, v in present.items() if k in ("branch", "flower", "fruit")})
    return {"row": row, "list": name, "t": t, "stage_name": out["stage_name"], "grown": n_grown}
