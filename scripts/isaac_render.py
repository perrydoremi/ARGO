#!/usr/bin/env python
"""Render a scene from the recovered cameras in Isaac Sim, one launch per call (``scripts/run_isaac.sh scripts/isaac_render.py ...``).

    isaac_render.py --scene outputs/o-sunny_row1/scenes/t0_default/scene.usd --cameras outputs/o-sunny_row1/scenes/t0_default/cameras.json \
        --out outputs/o-sunny_row1/scenes/t0_default/renders --kinds frame rectified --every 1 --size 600 960

The pipeline renders through the scene service instead (``argo.isaac``), which keeps one Isaac alive for a whole run. The
rendering itself is ``scenesim/isaac_service/render_cameras.py`` in both cases. Outputs per camera: ``<name>_rgb.png``,
``<name>_depth.npy``, ``<name>_seg.png``, ``<name>_seg.json``.
"""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--scene", required=True)
ap.add_argument("--cameras", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--kinds", nargs="+", default=["frame", "rectified"])
ap.add_argument("--captures", nargs="*", default=None, help="only cameras of these captures")
ap.add_argument("--every", type=int, default=1, help="render every n-th selected camera of each kind")
ap.add_argument("--names", nargs="*", default=None, help="render only these camera names")
ap.add_argument("--size", type=int, nargs=2, default=[600, 960], metavar=("W", "H"))
ap.add_argument("--subframes", type=int, default=32)
ap.add_argument("--renderer", default="RayTracedLighting", choices=["RayTracedLighting", "PathTracing"])
ap.add_argument("--aperture-mm", type=float, default=36.0)
ap.add_argument("--max", type=int, default=0, help="stop after this many renders (0 = all)")
ap.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE", help="a carb render setting, e.g. /rtx/ambientOcclusion/enabled=false")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402  (the pip install of Isaac Sim 6.0.1, whose version render_request checks)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from argo import gpus  # noqa: E402

simulation_app = SimulationApp(gpus.isaac_config({"renderer": args.renderer, "headless": True, "width": args.size[0], "height": args.size[1]}))

from scenesim.isaac_service import render_cameras  # noqa: E402

try:
    render_cameras.render_request(simulation_app, {"scene_usd": args.scene, "cameras_file": args.cameras, "out_dir": args.out,
                                                   "kinds": args.kinds, "captures": args.captures, "names": args.names, "every": args.every,
                                                   "max": args.max, "size": args.size, "subframes": args.subframes, "renderer": args.renderer,
                                                   "aperture_mm": args.aperture_mm, "settings": args.setting})
finally:
    simulation_app.close()
