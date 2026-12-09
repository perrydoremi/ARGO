"""Per-frame image layers: 0 wood, 1 sky, 2 post or anchor, 3 wire or irrigation line, 4 ground.

The sky is found by colour, the trellis is projected from the layout and the ground lies below the horizon. The maps are
written to ``outputs/<row>/layers/<camera>_layers.png``.
"""

from __future__ import annotations

import json
import logging

import cv2
import numpy as np

from argo import cameras, compare, config

from reconstruction import recon

log = logging.getLogger("argo.layers")

WOOD, SKY, POST, WIRE, GROUND = 0, 1, 2, 3, 4
POST_MARGIN_PX = 4
WIRE_HALF_PX = 1


def _grey_loose(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return (hsv[:, :, 1] < 0.26 * 255) & (hsv[:, :, 2] > 0.25 * 255)


def _draw_segment(mask: np.ndarray, cam: dict, a, b, radius_m: float, margin_px: int, n: int = 40) -> None:
    pts = np.linspace(0.0, 1.0, n)[:, None] * (np.asarray(b, float) - np.asarray(a, float))[None, :] + np.asarray(a, float)[None, :]
    u, v, z = cameras.project(pts, cam)
    f = float(np.asarray(cam["K"], float)[0, 0])
    H, W = mask.shape
    for k in range(n - 1):
        if z[k] < 0.3 or z[k + 1] < 0.3:
            continue
        if max(u[k], u[k + 1]) < -50 or min(u[k], u[k + 1]) > W + 50 or max(v[k], v[k + 1]) < -50 or min(v[k], v[k + 1]) > H + 50:
            continue
        thick = int(round(2 * f * radius_m / max(z[k], 0.3))) + 2 * margin_px
        cv2.line(mask, (int(round(u[k])), int(round(v[k]))), (int(round(u[k + 1])), int(round(v[k + 1]))), 255, max(thick, 1))


def layer_map(img_bgr: np.ndarray, cam: dict, layout: dict, inf: dict | None) -> np.ndarray:
    H, W = img_bgr.shape[:2]
    sky = compare.sky_mask_photo(img_bgr)
    hz = compare.horizon_row(sky)
    lab = np.full((H, W), WOOD, np.uint8)
    lab[hz:] = GROUND
    lab[sky] = SKY
    shift = np.asarray(layout["shift"], float)
    rows = layout.get("rows", [])
    x_lo = min(r["x_start"] for r in rows) if rows else -30.0
    x_hi = max(r["x_end"] for r in rows) if rows else 30.0
    wire_mask = np.zeros((H, W), np.uint8)
    for o in layout["objects"]:
        if o["kind"] == "wire" and o.get("row", 0) == 0:  # the working row's wires (the far rows' are a pixel wide and unreliable)
            r = float(o.get("radius", layout["wire_radius_m"]))
            for x in np.arange(x_lo, x_hi, 1.0):
                _draw_segment(wire_mask, cam, [x, o["y"], o["z"]], [x + 1.0, o["y"], o["z"]], r, WIRE_HALF_PX, n=3)
    post_mask = np.zeros((H, W), np.uint8)
    segs = []
    if inf:
        for s in inf["posts"]:
            segs.append((np.asarray(s["base"], float) + shift, np.asarray(s["top"], float) + shift, s["radius_m"]))
        for s in inf["anchors"]:
            segs.append((np.asarray(s["base"], float) + shift, np.asarray(s["top"], float) + shift, s["radius_m"]))
    else:
        for o in layout["objects"]:
            if o["kind"] == "pole":
                segs.append((np.array([o["x"], o["y"], 0.0]), np.array([o["x"], o["y"], layout["post_height_m"]]), 0.5 * layout["post_diameter_m"]))
    for a, b, r in segs:
        _draw_segment(post_mask, cam, a, b, r, POST_MARGIN_PX)
    grey = _grey_loose(img_bgr)
    post = (post_mask > 0) & grey & ~sky
    wire = (wire_mask > 0) & ~sky & ~post
    lab[wire] = WIRE
    lab[post] = POST
    return lab


def write_row(row: str, scene: str | None = config.FINAL_SCENE, kinds=("frame",), force: bool = False) -> int:
    """Layer maps for every camera of the given kinds. They are shared by every scene. With ``scene`` None the
    reconstruction's cameras in the row frame are used."""
    from argo import scene as scene_mod
    inf = recon.layout(config.fit_capture(row))
    layout = scene_mod.row_layout(row) if scene is None else json.loads((config.scene_dir(row, scene) / "layout.json").read_text())
    out = config.row_dir(row) / "layers"
    out.mkdir(exist_ok=True)
    n = 0
    for cam in cameras.load(row, scene):
        if cam["kind"] not in kinds or cam.get("capture") != config.fit_capture(row):
            continue
        path = out / f"{cam['name']}_layers.png"
        if path.exists() and not force:
            continue
        img = cv2.imread(str(recon.frames_dir(cam["capture"]) / cam["frame"]))
        if img is None:
            continue
        cv2.imwrite(str(path), layer_map(img, cam, layout, inf))
        n += 1
    if n:
        log.info("%s: %d layer maps written to %s", row, n, out)
    return n


def ensure(row: str, scene: str | None = config.FINAL_SCENE) -> int:
    """Layer maps for every frame camera that lacks one (the scene's cameras, or the reconstruction's with ``scene`` None)."""
    if scene is not None and not (config.scene_dir(row, scene) / "cameras.json").exists():
        return 0
    return write_row(row, scene, kinds=("frame",), force=False)


def load(row: str, name: str) -> np.ndarray | None:
    p = config.row_dir(row) / "layers" / f"{name}_layers.png"
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None
