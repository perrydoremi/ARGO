#!/usr/bin/env python
"""Physics check of a composed scene through the Isaac scene service: ``check`` from the pipeline (``ltreesim.pipeline.physics``), or
from the command line against a service started by hand (``scripts/run_isaac_service.sh``):

    python scenesim/scene_physics_check.py <scene dir>/<scene>_physics/scene.json <scene dir>/evaluate/physics.json

``<scene dir>`` is ``outputs/<input>/scenes/<scene>``. The service builds the stage from the scene JSON and checks that
no solid object floats above or is buried under the ground level z = 0. It then plays the timeline for ``--steps``
updates and judges every articulation by its link drift and NaNs. The verdict is written as JSON.
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scenesim.config import load_config  # noqa: E402
from scenesim.isaac_bridge import bridge_from_config  # noqa: E402


def check(bridge, scene_json, out_json, steps: int | None = None, views_dir=None, wait_s: float = 600.0) -> dict:
    """Build the scene from its JSON on the service, simulate it and judge it. The full record goes to ``out_json`` and the
    summary (status, stable, articulations, links, unstable objects, grounding issues, worst drift, seconds) is returned."""
    cfg = load_config()
    t0 = time.time()
    while not bridge.is_available():
        if time.time() - t0 > wait_s:
            raise RuntimeError("Isaac scene service not reachable")
        time.sleep(5)
    phys = cfg.get("physics", {})
    steps = steps or int(phys.get("sim_steps", 120))
    threshold = float(phys.get("translation_threshold_m", 0.2))
    t1 = time.time()
    built = bridge.build_scene(str(Path(scene_json).resolve()))
    if built.get("status") != "ok":
        raise RuntimeError(f"build_scene failed: {built.get('error')}")
    t2 = time.time()
    sim = bridge.simulate(steps=steps, translation_threshold=threshold)
    if sim.get("status") != "ok":
        raise RuntimeError(f"simulate failed: {sim.get('error')}")
    t3 = time.time()
    views = bridge.render_views(str(Path(views_dir).resolve())) if views_dir else None
    out = {"scene_json": str(scene_json), "build": built, "simulate": sim, "views": views,
           "seconds": {"build": round(t2 - t1, 1), "simulate": round(t3 - t2, 1)}, "steps": steps,
           "thresholds": {"translation_m": threshold}}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=1))
    return {"status": sim.get("status"), "stable": sim.get("stable"), "num_articulated": sim.get("num_articulated"),
            "num_links": sim.get("num_links"), "unstable": sim.get("unstable_objects"), "grounding": sim.get("grounding_issues"),
            "worst_link_drift": sim.get("worst_link_drift"), "sim_seconds": sim.get("sim_seconds"), "build_seconds": out["seconds"]["build"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_json")
    ap.add_argument("out_json")
    ap.add_argument("--steps", type=int, default=None, help="physics updates (default: config physics.sim_steps)")
    ap.add_argument("--wait", type=float, default=600.0, help="seconds to wait for the service")
    ap.add_argument("--views", default=None, help="also render the scene-level views into this directory")
    ap.add_argument("--port", type=int, default=None, help="the service's port (default: scenesim/config.json)")
    args = ap.parse_args()
    cfg = load_config()
    if args.port:
        cfg["isaac"]["port"] = args.port
    print(json.dumps(check(bridge_from_config(cfg), args.scene_json, args.out_json, steps=args.steps, views_dir=args.views, wait_s=args.wait)))


if __name__ == "__main__":
    main()
