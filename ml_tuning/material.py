"""Material extraction with Material Palette: the bark and the ground layers.

A ground layer's patch is the most uniform fully photographed window of its orthophoto texels (``layer_patch``). The
bark's patch is made of strips of the photographed trunks set side by side (``trunk_strips``, ``bark_patch``). Material
Palette inverts a patch into a texture concept and generates a tileable texture from it. That texture, matched to the
patch's colour, is the albedo and is decomposed into normal and roughness maps. The material tiles at the crop's metric
size. ``extract_all`` runs every extraction of a row.

Material Palette runs in its own environment (``ml_tuning/material_palette_run.py``): ``ARGO_MATPAL`` (the checkout,
with ``model.ckpt``) and ``ARGO_MATPAL_PYTHON`` (its interpreter). Outputs: ``background/materials/<layer>/`` and
``materials/bark/`` under ``outputs/<row>/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from reasoning.background import measure as bg

from argo import cameras, config

from reconstruction import recon

log = logging.getLogger("argo.material")

MATPAL_WORKERS = 3                    #: Material Palette runs side by side on the GPU (``ARGO_MATPAL_WORKERS``)
MP_ROOT = config.MATPAL_ROOT          #: the checkout (third_party/MaterialPalette, or ARGO_MATPAL)
MP_PYTHON = config.MATPAL_PYTHON      #: its interpreter (.envs/matpal/bin/python, or ARGO_MATPAL_PYTHON)
RUN_SCRIPT = Path(__file__).resolve().parent / "material_palette_run.py"   #: the extractor's steps, run in its env
EDGE_PX = 4     #: the layer's mask shrinks by this many texels, away from the border of the photographed area
PATCH_M = (4.0, 2.0, 1.0)   #: the extractor's input window is this wide (the first that fits)
PATCH_COVER = 0.98     #: a window needs this share of the layer's texels
UPSCALE = 4            #: the window is upscaled at least this much
MIN_PATCH_PX = 800     #: and to at least this side (px): Material Palette needs two 512 px crops of it
METHOD = f"patch{PATCH_M}x{UPSCALE}min{MIN_PATCH_PX}"   #: in the inputs' digest: a change of the input recipe re-extracts


def material_dir(row: str, layer: str) -> Path:
    return bg.out_dir(row) / "materials" / layer


def layer_mask(rec: dict, layer: str, shape: tuple) -> np.ndarray:
    """The orthophoto texels of ``layer`` that a frame photographed (bool, the orthophoto's shape)."""
    seen = cv2.imread(rec["seen"], cv2.IMREAD_GRAYSCALE) > 0
    lay = next((l for l in rec.get("layers") or [] if l["name"] == layer), None)
    if lay is None:
        raise ValueError(f"no layer {layer}; the layers are {[l['name'] for l in rec.get('layers') or []]}")
    m = cv2.resize(cv2.imread(lay["mask"], cv2.IMREAD_GRAYSCALE), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    k = 2 * EDGE_PX + 1
    return cv2.erode((seen & m).astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def layer_window(ortho: np.ndarray, mask: np.ndarray) -> tuple[tuple, int, float]:
    """The most uniform fully photographed window of a layer's texels (least low-frequency brightness variation), the
    largest of ``PATCH_M`` that fits: ((row, col), side in texels, side in m). Raises when none fits, and ``set_layers``
    then refuses the declaration."""
    lum = cv2.cvtColor(ortho, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = mask.shape
    for size_m in PATCH_M:
        k = int(round(size_m / bg.TEXEL_M))
        best, at = None, None
        for cy in range(0, h - k + 1, max(k // 4, 1)):
            for cx in range(0, w - k + 1, max(k // 4, 1)):
                if mask[cy:cy + k, cx:cx + k].mean() < PATCH_COVER:
                    continue
                score = float(cv2.blur(lum[cy:cy + k, cx:cx + k], (max(k // 8, 1), max(k // 8, 1))).std())
                if best is None or score < best:
                    best, at = score, (cy, cx)
        if at is not None:
            return at, k, size_m
    raise RuntimeError(f"no fully photographed window of {PATCH_M[-1]} m in the layer's texels")


def patch_scale(k: int) -> int:
    """How much a window of ``k`` texels is upscaled: ``UPSCALE``, or more when that leaves it under ``MIN_PATCH_PX``."""
    return max(UPSCALE, -(-MIN_PATCH_PX // max(k, 1)))


def layer_patch(ortho: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """The extractor's input for a layer: its ``layer_window`` (dark specks such as stones and holes inpainted), upscaled
    ``patch_scale`` times. Returns (patch, width in m)."""
    at, k, size_m = layer_window(ortho, mask)
    patch = ortho[at[0]:at[0] + k, at[1]:at[1] + k].copy()
    pl = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = (pl < 0.55 * cv2.medianBlur(patch, 31).mean(axis=-1)).astype(np.uint8)
    patch = cv2.inpaint(patch, cv2.dilate(dark, np.ones((5, 5), np.uint8)), 5, cv2.INPAINT_TELEA)
    return cv2.resize(patch, (k * patch_scale(k), k * patch_scale(k)), interpolation=cv2.INTER_CUBIC), size_m


def inputs_digest(rec: dict, mask: np.ndarray) -> str:
    """The extraction's inputs: the orthophoto, the layer's texels and the input recipe. Any change re-extracts."""
    return hashlib.sha1(METHOD.encode() + Path(rec["ortho"]).read_bytes() + np.packbits(mask).tobytes()).hexdigest()[:16]


def extract(row: str, layer: str, force: bool = False) -> dict:
    """Run Material Palette on the layer's patch (``layer_patch``). Returns the material record (also ``meta.json``)."""
    rec = bg.load(row)
    d = material_dir(row, layer)
    meta = d / "meta.json"
    ortho = cv2.imread(rec["ortho"])
    mask = layer_mask(rec, layer, ortho.shape)
    digest = inputs_digest(rec, mask)
    if meta.exists() and not force and json.loads(meta.read_text()).get("inputs") == digest:
        return json.loads(meta.read_text())
    if force and d.exists():
        shutil.rmtree(d)
    out = run_extractor(d, layer, lambda: layer_patch(ortho, mask), digest, bg.TEXEL_M)
    log.info("%s: material of %s extracted from a %.0f m patch, %d crops of %d px (tile %.2f m), roughness %.2f", row, layer, out["patch_m"], out["crops"],
             out["crop_px"], out["tile_m"], out["roughness_mean"] or 0.0)
    return out


def match_albedo_to_patch(patch_path: Path, albedo_path: Path) -> list:
    """Scale the extracted albedo, per channel in linear RGB, so that its mean is the photographed patch's: every surface
    starts at its photographed colour. Returns the per-channel factors applied."""
    patch, albedo = cv2.imread(str(patch_path)), cv2.imread(str(albedo_path))
    if patch is None or albedo is None:
        return [1.0, 1.0, 1.0]
    p_lin, a_lin = bg.to_linear(patch), bg.to_linear(albedo)
    k = p_lin.reshape(-1, 3).mean(axis=0) / np.maximum(a_lin.reshape(-1, 3).mean(axis=0), 1e-4)
    cv2.imwrite(str(albedo_path), bg.to_srgb8(a_lin * k[None, None, :]))
    return [round(float(x), 4) for x in k[::-1]]       # rgb order


def run_extractor(d: Path, name: str, make_patch, digest: str, texel_m: float) -> dict:
    """Material Palette on the patch that ``make_patch()`` returns as ``(image, size_m)``, run under ``d``. The inputs'
    ``digest`` lets the same inputs resume and other inputs start over. Returns the material record (also ``d/meta.json``)."""
    meta = d / "meta.json"
    if not (MP_ROOT / "pipeline.py").exists() or not MP_PYTHON.exists():
        raise RuntimeError(f"Material Palette not found: checkout {MP_ROOT}, interpreter {MP_PYTHON} (ARGO_MATPAL, ARGO_MATPAL_PYTHON)")
    stamp = d / "inputs.txt"            # beside the run folder: the tool wants one image file in there
    if d.exists() and (not stamp.exists() or stamp.read_text() != digest):
        shutil.rmtree(d)                 # a run on other inputs. The same inputs resume (the pipeline skips the stages done).
    if not stamp.exists():
        (d / "run" / "masks").mkdir(parents=True, exist_ok=True)
        patch, size_m = make_patch()
        cv2.imwrite(str(d / "run" / f"{name}.png"), patch)
        cv2.imwrite(str(d / "patch.png"), patch)
        cv2.imwrite(str(d / "run" / "masks" / f"{name}.png"), np.full(patch.shape[:2], 255, np.uint8))
        scale = patch.shape[0] / max(int(round(size_m / texel_m)), 1)       # the upscale applied: the tile's size in m follows from it
        (d / "patch.json").write_text(json.dumps({"size_m": size_m, "scale": scale}))
        stamp.write_text(digest)             # last: a run with the stamp has its whole input
    with open(d / "material_palette.log", "w") as logf:
        subprocess.run([str(MP_PYTHON), str(RUN_SCRIPT), str((d / "run").resolve())], check=True, cwd=str(MP_ROOT),
                       env=dict(os.environ, PYTHONPATH=str(MP_ROOT)), stdout=logf, stderr=subprocess.STDOUT)
    normals = sorted((d / "run").rglob("out_renorm/*_normals.png"))      # the generation matched to the region
    if not normals:
        raise RuntimeError(f"Material Palette wrote no decomposition under {d / 'run'}; see {d / 'material_palette.log'}")
    stem = normals[0].name[:-len("_normals.png")]
    src = normals[0].parent
    files = {"patch": str(d / "patch.png")}
    # The matched texture is the albedo. The decomposition's own albedo is not used.
    for key, suffix in (("albedo", ".png"), ("normal", "_normals.png"), ("roughness", "_roughness.png")):
        q = src / f"{stem}{suffix}"
        if q.exists():
            shutil.copy(q, d / f"{key}.png")
            files[key] = str(d / f"{key}.png")
    if "albedo" in files:
        match = match_albedo_to_patch(d / "patch.png", Path(files["albedo"]))
    crops = sorted((d / "run" / "crops" / name).glob("*_x*.png"))
    crop_px = int(re.search(r"_x(\d+)\.png$", crops[0].name).group(1)) if crops else 256
    rough = cv2.imread(files["roughness"], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 if "roughness" in files else None
    pj = json.loads((d / "patch.json").read_text())
    size_m, scale = pj["size_m"], float(pj.get("scale", UPSCALE))
    out = {"method": "material_palette", "layer": name, "inputs": digest, "patch_m": size_m, "crop_px": crop_px,
           "tile_m": round(crop_px / scale * texel_m, 3), "crops": len(crops),
           "roughness_mean": round(float(rough.mean()), 4) if rough is not None else None, "files": files,
           "albedo_match": match if "albedo" in files else None}
    meta.write_text(json.dumps(out, indent=1))
    shutil.rmtree(d / "run", ignore_errors=True)            # the tool's inputs and intermediates are not read again
    (d / "material_palette.log").unlink(missing_ok=True)
    return out


# ------------------------------------------------------------------ the bark
BARK_TEXEL_M = 0.002        #: a bark patch's pixel, in metres on the trunk
BARK_TRUNK_M = (0.12, 1.3)  #: the trunk is taken from this height to this: above the snow and the graft, below most branching
BARK_BAND = 0.5             #: the central share of the trunk's width that is taken (the edges carry the background and the shading falloff)
BARK_STRIPS = 16            #: the trunks seen widest, side by side in the patch
BARK_MIN_PX = 12            #: a trunk narrower than this in the photograph is not used
BARK_MIN_COVER = 0.6        #: the share of a strip's pixels that must read as the trunk rather than what stands beside it
BARK_MIN_CONTRAST = 12.0    #: how much (Lab) the trunk band must differ from what stands beside it to count as found
BARK_METHOD = f"bark{BARK_TRUNK_M}x{BARK_BAND}s{BARK_STRIPS}t{BARK_TEXEL_M}x{UPSCALE}"


def bark_dir(row: str) -> Path:
    return config.row_dir(row) / "materials" / "bark"


def _frame_image(cam: dict) -> tuple[np.ndarray, float] | None:
    """The camera's photograph at the fullest resolution on disk and the scale from the working size to it."""
    for root in (config.capture_frames(cam["capture"]), recon.frames_dir(cam["capture"])):
        for q in (root / cam["frame"], (root / cam["frame"]).with_suffix(".png"), (root / cam["frame"]).with_suffix(".jpg")):
            if q.exists():
                img = cv2.imread(str(q))
                if img is not None:
                    return img, img.shape[1] / cam["size"][0]
    return None


def trunk_strips(row: str, scene: str) -> tuple[list, list]:
    """Every tree's trunk straightened out of the photograph that sees it widest. A strip has ``BARK_TEXEL_M`` pixels and
    covers the central ``BARK_BAND`` of the cylinder's width over the heights ``BARK_TRUNK_M``. Returns the
    ``BARK_STRIPS`` widest as (strips, their sources)."""
    from ltreesim.tree import Tree
    layout = json.loads((config.scene_dir(row, scene) / "layout.json").read_text())
    cams = [c for c in cameras.load(row, scene) if c["kind"] == "frame" and c.get("capture") == config.fit_capture(row)]
    root = Path(layout["trees_root"])
    strips, images, labs, why = [], {}, {}, {}
    lo, hi = BARK_TRUNK_M
    n_along = int(round((hi - lo) / BARK_TEXEL_M))
    for o in layout["objects"]:
        if o["kind"] != "tree" or o["row"] != 0:
            continue
        tree_file = root / o["variant"] / "tree.json"
        tree = Tree.load(tree_file)
        pts, rads = tree.pts(0), tree.r(0)
        if len(pts) < 2 or pts[:, 2].max() < lo + 0.3:
            why["trunk too short"] = why.get("trunk too short", 0) + 1
            continue
        s_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        z_to_s = np.interp(np.linspace(lo, min(hi, float(pts[:, 2].max())), n_along), pts[:, 2], s_arc)
        P = np.stack([np.interp(z_to_s, s_arc, pts[:, k]) for k in range(3)], axis=1)
        R = np.interp(z_to_s, s_arc, rads)
        a = np.radians(o["yaw"])
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        P = P @ rot.T + np.array([o["x"], o["y"], 0.0])
        best = None
        for cam in cams:
            K, Rc, C = (np.asarray(cam[k], float) for k in ("K", "R_wc", "C"))
            X = (P - C) @ Rc.T
            if X[:, 2].min() < 0.5:
                continue
            u, v = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
            W, H = cam["size"]
            margin = 0.06 * W
            if u.min() < margin or u.max() > W - margin or v.min() < margin or v.max() > H - margin:
                continue
            width = K[0, 0] * 2 * R / X[:, 2]                 # the trunk's width in working pixels along it
            if best is None or width.mean() > best[0]:
                best = (float(width.mean()), cam, u, v, width)
        if best is None:
            why["no camera sees the whole trunk"] = why.get("no camera sees the whole trunk", 0) + 1
            continue
        _, cam, u, v, width = best
        if cam["name"] not in images:
            images[cam["name"]] = _frame_image(cam)
        if images[cam["name"]] is None:
            why["no photograph"] = why.get("no photograph", 0) + 1
            continue
        img, scale = images[cam["name"]]
        if best[0] * scale < BARK_MIN_PX:
            why["trunk too narrow"] = why.get("trunk too narrow", 0) + 1
            continue
        u, v, width = u * scale, v * scale, width * scale
        d = np.gradient(np.stack([u, v], axis=1), axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        normal = np.stack([-d[:, 1], d[:, 0]], axis=1)         # across the trunk in the image
        if cam["name"] not in labs:
            labs[cam["name"]] = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab = labs[cam["name"]]
        shift, contrast = align_to_trunk(lab, u, v, width, normal)   # the tree stands a few cm off the photograph: slide across
        if contrast < BARK_MIN_CONTRAST:
            why["no trunk stands out under the strip"] = why.get("no trunk stands out under the strip", 0) + 1
            continue
        u, v = u + shift * normal[:, 0], v + shift * normal[:, 1]
        n_across = max(int(round(BARK_BAND * 2 * float(R.mean()) / BARK_TEXEL_M)), 6)
        t = np.linspace(-0.5, 0.5, n_across)
        map_x = (u[:, None] + BARK_BAND * width[:, None] * t[None, :] * normal[:, 0:1]).astype(np.float32)
        map_y = (v[:, None] + BARK_BAND * width[:, None] * t[None, :] * normal[:, 1:2]).astype(np.float32)
        strip = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)[::-1]     # the base at the bottom
        side = side_colour(lab, u, v, width, normal)[::-1]
        on_wood = wood_pixels(cv2.remap(lab, map_x, map_y, cv2.INTER_LINEAR)[::-1], side)
        if on_wood.mean() < BARK_MIN_COVER:
            why["strip off the trunk"] = why.get("strip off the trunk", 0) + 1
            continue
        strip = cv2.inpaint(strip, (~on_wood).astype(np.uint8), 3, cv2.INPAINT_TELEA)   # pixels off the trunk (snow, sky, soil) are painted over
        strips.append((best[0] * scale, strip, {"tree": o["tree_index"], "frame": cam["frame"], "width_px": round(best[0] * scale, 1),
                                                "wood_cover": round(float(on_wood.mean()), 2), "file": str(tree_file)}))
    strips.sort(key=lambda x: -x[0])
    log.info("%s: %d trunks usable for the bark%s", row, len(strips), f"; left out: {why}" if why else "")
    return [st for _, st, _ in strips[:BARK_STRIPS]], [src for _, _, src in strips[:BARK_STRIPS]]


def _sample(lab: np.ndarray, u: np.ndarray, v: np.ndarray, offsets: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Lab colours at ``offsets`` (pixels across the trunk, per sample along it) from the axis ``(u, v)``: ``(n, k, 3)``."""
    H, W = lab.shape[:2]
    x = np.clip(u[:, None] + offsets * normal[:, 0:1], 0, W - 1).astype(int)
    y = np.clip(v[:, None] + offsets * normal[:, 1:2], 0, H - 1).astype(int)
    return lab[y, x]


def side_colour(lab: np.ndarray, u: np.ndarray, v: np.ndarray, width: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The colour beside the trunk, per sample along it: the median over both sides at 1 to 1.6 widths out."""
    t = np.concatenate([np.linspace(1.0, 1.6, 4), -np.linspace(1.0, 1.6, 4)])
    return np.median(_sample(lab, u, v, width[:, None] * t[None, :], normal), axis=1)


def align_to_trunk(lab: np.ndarray, u: np.ndarray, v: np.ndarray, width: np.ndarray, normal: np.ndarray, reach: float = 3.0) -> tuple[np.ndarray, float]:
    """The shift across the trunk (per sample: a constant and a lean, in pixels) under which the strip's central band differs
    most from what stands beside it, searched within ``reach`` trunk widths. Returns (shift per sample, that contrast in Lab)."""
    n = len(u)
    rel = np.linspace(-1.0, 1.0, n)
    band = np.linspace(-0.5, 0.5, 5) * BARK_BAND
    w = float(width.mean())
    best = (0.0, np.zeros(n))
    for c in np.arange(-reach * w, reach * w + 1e-6, max(w / 4, 1.0)):
        for lean in np.linspace(-w, w, 7):
            shift = c + lean * rel
            inner = _sample(lab, u + shift * normal[:, 0], v + shift * normal[:, 1], width[:, None] * band[None, :], normal)
            side = side_colour(lab, u + shift * normal[:, 0], v + shift * normal[:, 1], width, normal)
            contrast = float(np.linalg.norm(inner - side[:, None, :], axis=2).mean())
            if contrast > best[0]:
                best = (contrast, shift)
    return best[1], best[0]


def wood_pixels(strip_lab: np.ndarray, side: np.ndarray) -> np.ndarray:
    """The strip's pixels that belong to the trunk: closer to the strip's own median colour than to what stands beside it."""
    bark = np.median(strip_lab.reshape(-1, 3), axis=0)
    d_bark = np.linalg.norm(strip_lab - bark, axis=2)
    d_side = np.linalg.norm(strip_lab - side[:, None, :], axis=2)
    return d_bark <= d_side


def check_bark_inputs(row: str, scene: str = "initial_plain") -> int:
    """The number of photographed trunks the bark can be extracted from. Raises when there is none, so that ``scene --init``
    fails on it and not the tune stage, which runs the extractor."""
    strips, _ = trunk_strips(row, scene)
    if not strips:
        raise RuntimeError("no trunk is seen wide enough in the photographs for a bark material")
    return len(strips)


def bark_patch(strips: list) -> tuple[np.ndarray, float]:
    """The strips side by side, each brought to the median strip's brightness. The patch is upscaled ``UPSCALE`` times.
    Returns (patch, its height in m)."""
    if not strips:
        raise RuntimeError("no trunk is seen wide enough in the photographs for a bark material")
    lum = [float(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).mean()) for s in strips]
    target = float(np.median(lum))
    h = min(s.shape[0] for s in strips)
    cols = [np.clip(s[:h].astype(np.float32) * (target / max(l, 1.0)), 0, 255).astype(np.uint8) for s, l in zip(strips, lum)]
    patch = np.concatenate(cols, axis=1)
    patch = cv2.resize(patch, (patch.shape[1] * UPSCALE, patch.shape[0] * UPSCALE), interpolation=cv2.INTER_CUBIC)
    return patch, h * BARK_TEXEL_M


def extract_bark(row: str, scene: str = "initial_plain", force: bool = False) -> dict:
    """The bark material of the row from its photographed trunks (``trunk_strips``, ``bark_patch``, Material Palette). It is
    written to ``materials/bark/`` and into ``appearance.json`` as ``bark`` with a unit gain, and cached on its inputs."""
    strips, sources = trunk_strips(row, scene)
    digest = hashlib.sha1((BARK_METHOD + json.dumps(sources, sort_keys=True)).encode() + b"".join(Path(s["file"]).read_bytes() for s in sources)).hexdigest()[:16]
    d = bark_dir(row)
    meta = d / "meta.json"
    if meta.exists() and not force and json.loads(meta.read_text()).get("inputs") == digest:
        out = json.loads(meta.read_text())
    else:
        if force and d.exists():
            shutil.rmtree(d)
        out = run_extractor(d, "bark", lambda: bark_patch(strips), digest, BARK_TEXEL_M)
        out["sources"] = sources
        meta.write_text(json.dumps(out, indent=1))
        log.info("%s: bark material from %d trunks (%s px wide), %d crops of %d px (tile %.2f m), roughness %.2f", row, len(sources),
                 ", ".join(str(int(s["width_px"])) for s in sources), out["crops"], out["crop_px"], out["tile_m"], out["roughness_mean"] or 0.0)
    app = bg.load_appearance(row)
    if (app.get("bark") or {}).get("material", {}).get("inputs") != digest:
        app["bark"] = {"material": {k: out[k] for k in ("files", "tile_m", "roughness_mean", "inputs")}, "gain": [1.0, 1.0, 1.0],
                       "roughness": out["roughness_mean"] or 0.8, "specular": 0.1}
        bg.save_appearance(row, app)
    return app["bark"]


def extract_all(row: str, force: bool = False) -> dict:
    """Every material of the final scene: the bark from the photographed trunks (``appearance.json``) and each declared
    ground layer's material from its orthophoto texels, written into the default background record with the ground as
    photographed (``ground_albedo``). Cached on the inputs' digests. Returns the record."""
    rec = bg.load(row)
    if rec is None or not rec.get("layers"):
        raise RuntimeError(f"{row}: no default background with declared ground layers (run `background` first)")
    # independent Material Palette runs (a few GB of GPU memory each), side by side
    jobs = {"bark": lambda: extract_bark(row, "initial_plain", force=force)}
    jobs.update({lay["name"]: (lambda name=lay["name"]: extract(row, name, force=force)) for lay in rec["layers"]})
    workers = max(1, min(int(os.environ.get("ARGO_MATPAL_WORKERS", MATPAL_WORKERS)), len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        results = {name: f.result() for name, f in futures.items()}
    for lay in rec["layers"]:
        lay["material"] = results[lay["name"]]
    masks = [cv2.imread(lay["mask"], cv2.IMREAD_GRAYSCALE) > 0 for lay in rec["layers"]]
    rec["ground_albedo"] = str(bg.ground_albedo(rec, masks, bg.dominant_layer(rec["layers"])))
    bg.record_path(row).write_text(json.dumps(rec, indent=1))
    return rec
