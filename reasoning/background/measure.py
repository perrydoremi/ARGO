"""Background parsing: the ground and the sky around the row, measured from the frames and the cloud.

``measure`` builds the terrain, the ground texture, the shadow mask, the sky map and the sun, and ``ground_classes`` and
``set_layers`` split the ground into the layers the agent declares. ``refine`` fits the sky and ground gains and the sun
strength by rendering, and ``generative`` writes the record of a background composed from Poly Haven assets.

The background agent sets the hypotheses of the measurement (``DEFAULT_PARAMS``) per capture. Outputs under
``outputs/<row>/background/``: ``<name>.json`` (the record), ``terrain.npz``, ``ortho.png``, ``seen.png``,
``shadow_mask.png``, ``sky.hdr``, ``layers/`` and ``ground_albedo.png``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from argo import cameras, config, evaluate

from reconstruction import recon

log = logging.getLogger("argo.background")

CELL_M = 0.5            #: ground cells of the height field
GROUND_MAX_Z = 0.3      #: cloud points below this (row frame) can be ground
GROUND_PCT = 10         #: the ground of a cell: this percentile of its low points
MIN_CELL_POINTS = 30    #: ground points a height-field cell needs
GRID_M = 0.1            #: vertex spacing of the terrain mesh inside the box (the layers' edges step at this size)
BOX_MARGIN_M = (8.0, 6.0)   #: margin (x, y) in m around the trees' x range and the cameras' and ground's y range: the inner box
FAR_M = 400.0           #: the ground plane reaches this far from the inner box
OUTER_GROWTH = 1.35     #: outer vertex spacing grows by this factor per ring
TEXEL_M = 0.02          #: orthophoto resolution
ORTHO_RANGE_M = 10.0    #: a frame contributes to a texel only this close
ORTHO_STEP = 2          #: every n-th frame bakes the orthophoto
OUTLIER_LIN = 0.12      #: second pass: samples farther than this (linear RGB) from the first mean are dropped
SHADOW_WINDOW_M = 1.0   #: cast shadows: darker than SHADOW_RATIO of the lit mean over this window
SHADOW_RATIO = 0.7    #: a texel darker than this fraction of its lit surroundings is shadow (the agent may change it)
SHADOW_PRIOR_RATIO = 0.92    #: where a post or a tree casts its shadow by geometry, this much darker already counts
SHADOW_SOFT_TEXELS = 2       #: the geometric shadow is drawn this much wider than the caster (soft edges, placement error)
GAIN_MAX_SHADOW = 4.0        #: a shadow texel is lifted at most this much
SHADOW_CASTER_SCENES = (config.REFINE_SCENE, "initial_plain")   #: the scene whose trees and posts cast the shadows: the first that exists
ENV_W, ENV_H = 64, 1024   #: the sky map: one colour per elevation (row), so a narrow lat-long strip
SKY_MIN_PIXELS = 50       #: pixels an elevation row needs to be measured. The rest is interpolated.
BAND_DEG = (0.0, 0.0)   #: elevation band (deg) above the horizon kept as the distant backdrop in the sky map. (0, 0) is off.
BAND_FAR_M = 25.0       #: a pixel of the far band must lie beyond this stereo depth (or beyond the stereo's reach): the backdrop, not the next rows
from scenesim.scene_builder import MEASURED_DOME_INTENSITY as DOME_INTENSITY, MEASURED_SUN_INTENSITY as SUN_INTENSITY  # noqa: E402
REFINE_VIEWS = 8    #: frames rendered per step of the gain fit
GAINS = {"sky": "sky_gain", "ground": "ground_gain"}   #: region -> the gain fitted on it
REFINE_STEPS = 3    #: steps of the gain fit
DAMPING = 0.8    #: each step moves a gain this power of the way to its target
GAIN_BOUNDS = (0.25, 4.0)    #: the fitted gains stay within (min, max)

# The hypotheses of the measurement.
DEFAULT_PARAMS = {
    "sky": {"method": "blue", "v_min": 0.55, "s_max": 0.25},   # blue: the image layers' colour rule. bright: overcast (value high, saturation low).
    "shadow_removal": True, "shadow_ratio": SHADOW_RATIO,
    "sun": {"mode": "none", "azimuth_deg": None, "elevation_deg": None},   # fixed: the agent's direction (read off the post shadows). none: overcast.
    "band_deg": list(BAND_DEG),
}


def merged_params(params: dict | None) -> dict:
    """``DEFAULT_PARAMS`` updated (one level deep) with ``params``."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT_PARAMS.items()}
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update({kk: vv for kk, vv in v.items() if vv is not None})
        elif v is not None:
            out[k] = v
    return out


def sky_mask(photo_bgr: np.ndarray, lay: np.ndarray | None, sky: dict) -> np.ndarray:
    """The sky pixels under the chosen rule: ``blue`` (clear sky by colour), ``bright`` (bright, unsaturated, connected to the top), ``layers``."""
    method = sky.get("method", "blue")
    if method == "layers" and lay is not None:
        return lay == 1
    if method == "bright":
        hsv = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2HSV)
        m = (hsv[..., 2] > 255 * float(sky.get("v_min", 0.55))) & (hsv[..., 1] < 255 * float(sky.get("s_max", 0.25)))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if not sky.get("connected", True):
            return m > 0            # the colour test alone (snow and a white sky pass it alike)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        keep = np.zeros(n, bool)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_TOP] < 0.05 * m.shape[0] and stats[i, cv2.CC_STAT_AREA] > 0.002 * m.size:
                keep[i] = True      # a component that reaches the top of the frame
        return keep[labels]
    from argo import compare
    return compare.sky_mask_photo(photo_bgr)


# ------------------------------------------------------------------ colour
def to_linear(bgr8: np.ndarray) -> np.ndarray:
    """8-bit sRGB (BGR) -> linear RGB float32."""
    c = bgr8[..., ::-1].astype(np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb8(lin_rgb: np.ndarray) -> np.ndarray:
    """linear RGB -> 8-bit sRGB (BGR)."""
    c = np.clip(lin_rgb, 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(np.round(s[..., ::-1] * 255.0), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ paths and inputs
def out_dir(row: str) -> Path:
    d = config.row_dir(row) / "background"
    d.mkdir(parents=True, exist_ok=True)
    return d


DEFAULT = config.DEFAULT     #: the background reasoned from the input images. Generative ones carry the name they were made under.


def record_path(row: str, name: str = DEFAULT) -> Path:
    """``background/<name>.json``: the measured background, or a generative one."""
    return out_dir(row) / f"{name}.json"


def load(row: str, name: str = DEFAULT) -> dict | None:
    p = record_path(row, name)
    return json.loads(p.read_text()) if p.exists() else None


def appearance_path(row: str) -> Path:
    """``appearance.json``: the foreground's materials (bark, posts), tuned against the photographs once and used by every scene."""
    return config.row_dir(row) / "appearance.json"


def load_appearance(row: str) -> dict:
    p = appearance_path(row)
    return json.loads(p.read_text()) if p.exists() else {}


def save_appearance(row: str, rec: dict) -> None:
    appearance_path(row).write_text(json.dumps(rec, indent=1))


def _pairs(row: str, scene: str | None) -> dict:
    """frame file -> rectified camera, of the scene's cameras or the reconstruction's."""
    from refinement import refine
    capture = config.fit_capture(row)
    if scene is None:
        cams = json.loads((config.recon_dir(capture) / "cameras.json").read_text())["cameras"]
    else:
        cams = [c for c in cameras.load(row, scene) if c.get("capture") == capture]
    return refine.stereo_pairs(cams)


def _frames(row: str, scene: str | None) -> tuple[list, np.ndarray]:
    """The frame cameras and the frame's shift: of the scene, or of the reconstruction (row frame) when ``scene`` is None."""
    capture = config.fit_capture(row)
    if scene is None:
        cams = json.loads((config.recon_dir(capture) / "cameras.json").read_text())["cameras"]
        return [c for c in cams if c["kind"] == "frame"], np.zeros(3)
    layout = json.loads((config.scene_dir(row, scene) / "layout.json").read_text())
    cams = [c for c in cameras.load(row, scene) if c["kind"] == "frame" and c.get("capture") == capture]
    return cams, np.asarray(layout["shift"], float)


def ground_hits(cam: dict, plane, max_range_m: float = 80.0) -> np.ndarray:
    """Pixels whose ray meets the ground plane within ``max_range_m`` [H, W]: whatever their colour, they are not sky."""
    d = ray_dirs(cam)
    C = np.asarray(cam["C"], float)
    a, b, c = plane
    n = np.array([-b, -c, 1.0])            # z - a - b x - c y = 0
    denom = d @ n
    t = (a + b * C[0] + c * C[1] - C[2]) / np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    return (denom < 0) & (t > 0) & (t < max_range_m)


def _view(row: str, cam: dict, sky: dict | None = None, plane=None):
    """(linear photo RGB, image layers, row mask) of one camera. ``sky`` replaces the layers' sky rule. ``plane`` makes every
    pixel whose ray meets the ground plane ground, never sky."""
    photo = cv2.imread(str(recon.frames_dir(cam["capture"]) / cam["frame"]))
    lay = cv2.imread(str(config.row_dir(row) / "layers" / f"{cam['name']}_layers.png"), cv2.IMREAD_GRAYSCALE)
    if photo is None or lay is None:
        return None
    hit = None
    if plane is not None:
        hit = ground_hits(cam, plane)
        hit = hit if hit.shape == lay.shape else None
    lay = lay.copy()
    if sky is not None and sky.get("method", "blue") != "layers":
        m = sky_mask(photo, lay, sky)
        above = ~hit if hit is not None else np.ones(lay.shape, bool)
        lay[(lay == 1) & ~m & above] = 0
        lay[m & above & np.isin(lay, (0, 1))] = 1
        if hit is not None:         # sky-coloured pixels on the ground (snow, bleached soil) are ground
            raw = sky_mask(photo, lay, dict(sky, connected=False))
            lay[hit & raw & np.isin(lay, (0, 1))] = 4
    if hit is not None:
        lay[hit & (lay == 1)] = 4
        lay[~hit & (lay == 4)] = 0
    _, rowmask = evaluate.row_projection(cam)
    rowmask = np.zeros(lay.shape, bool) if rowmask is None else cv2.dilate(rowmask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return to_linear(photo), lay, rowmask


# ------------------------------------------------------------------ 1. terrain geometry
def measure_ground(row: str, shift: np.ndarray, max_z: float = GROUND_MAX_Z, percentile: float = GROUND_PCT) -> dict:
    """The ground's plane and height-field cells (``CELL_M``) from the cloud points below ``max_z``, in the row frame shifted by ``shift``."""
    P, _ = recon.cloud(config.fit_capture(row))
    P = P[P[:, 2] < max_z] + shift
    ix = np.floor(P[:, 0] / CELL_M).astype(int)
    iy = np.floor(P[:, 1] / CELL_M).astype(int)
    key = (ix - ix.min()) * (iy.max() - iy.min() + 1) + (iy - iy.min())
    order = np.argsort(key)
    key, P = key[order], P[order]
    starts = np.flatnonzero(np.r_[True, np.diff(key) > 0])
    ends = np.r_[starts[1:], len(key)]
    cells = []
    for s, e in zip(starts, ends):
        if e - s >= MIN_CELL_POINTS:
            z = np.percentile(P[s:e, 2], percentile)
            cells.append(((np.floor(P[s, 0] / CELL_M) + 0.5) * CELL_M, (np.floor(P[s, 1] / CELL_M) + 0.5) * CELL_M, z))
    cells = np.array(cells)
    plane = fit_plane(cells)
    resid = cells[:, 2] - plane_z(plane, cells[:, 0], cells[:, 1])
    keep = np.abs(resid) < 0.15
    log.info("%s: ground from %d cells: plane z = %.3f %+.4f x %+.4f y, residual %.3f m rms (%d outlier cells)", row, len(cells),
             plane[0], plane[1], plane[2], float(np.sqrt(np.mean(resid[keep] ** 2))), int((~keep).sum()))
    return {"plane": plane.tolist(), "cells": cells[keep].tolist(), "rms_m": float(np.sqrt(np.mean(resid[keep] ** 2))), "outlier_cells": int((~keep).sum())}


def fit_plane(cells: np.ndarray, rounds: int = 3) -> np.ndarray:
    """z = a + b x + c y by least squares, refitted without the cells more than 3 rms off."""
    use = np.ones(len(cells), bool)
    coef = np.zeros(3)
    for _ in range(rounds):
        A = np.c_[np.ones(use.sum()), cells[use, 0], cells[use, 1]]
        coef = np.linalg.lstsq(A, cells[use, 2], rcond=None)[0]
        r = cells[:, 2] - plane_z(coef, cells[:, 0], cells[:, 1])
        rms = max(float(np.sqrt(np.mean(r[use] ** 2))), 0.01)
        use = np.abs(r) < 3 * rms
    return coef


def plane_in(rec: dict | None, shift) -> list | None:
    """The record's ground plane (row frame) expressed in a frame shifted by ``shift`` (the scene's)."""
    if not rec or not rec.get("ground", {}).get("plane"):
        return None
    a, b, c = rec["ground"]["plane"]
    sx, sy, sz = (float(v) for v in shift)
    return [a - b * sx - c * sy + sz, b, c] if rec.get("frame") == "row" else [a, b, c]


def plane_z(coef, x, y):
    return coef[0] + coef[1] * np.asarray(x) + coef[2] * np.asarray(y)


def inner_box(row: str, shift: np.ndarray, cams: list, ground: dict) -> tuple:
    """(x0, x1, y0, y1): the trees' x range and the cameras' and ground's y range, with ``BOX_MARGIN_M``."""
    xs = [t["x_m"] + shift[0] for t in recon.layout(config.fit_capture(row))["trees"]]
    cy = [c["C"][1] for c in cams]
    gy = [c[1] for c in ground["cells"]]
    mx, my = BOX_MARGIN_M
    return (min(xs) - mx, max(xs) + mx, min(min(cy), min(gy)) - my, max(max(cy), max(gy)) + my)


def _axis(lo: float, hi: float, step: float, far: float) -> np.ndarray:
    """Vertex coordinates: ``step`` inside [lo, hi], growing by ``OUTER_GROWTH`` outwards to ``far`` beyond."""
    inner = np.linspace(lo, hi, int(round((hi - lo) / step)) + 1)
    out, d, s = [], 0.0, step
    while d < far:
        s *= OUTER_GROWTH
        d += s
        out.append(d)
    out = np.array(out)
    return np.r_[lo - out[::-1], inner, hi + out]


def terrain_mesh(ground: dict, box: tuple) -> dict:
    """One mesh: the height field inside the box (``GRID_M``), level to ``FAR_M`` beyond it on a growing grid.
    ``st`` is the world position in metres (a layer's material tiles on it at its own size)."""
    x0, x1, y0, y1 = box
    xs, ys = _axis(x0, x1, GRID_M, FAR_M), _axis(y0, y1, GRID_M, FAR_M)
    X, Y = np.meshgrid(xs, ys)          # [ny, nx]
    plane = np.asarray(ground["plane"])
    # The plane inside the box, level beyond it.
    Z = plane_z(plane, np.clip(X, x0, x1), np.clip(Y, y0, y1))
    cells = np.asarray(ground["cells"])
    resid = cells[:, 2] - plane_z(plane, cells[:, 0], cells[:, 1])
    ins_x = (xs >= x0 - 1e-9) & (xs <= x1 + 1e-9)
    ins_y = (ys >= y0 - 1e-9) & (ys <= y1 + 1e-9)
    gx, gy = xs[ins_x], ys[ins_y]
    field, weight = np.zeros((len(gy), len(gx))), np.zeros((len(gy), len(gx)))
    jx = np.clip(np.round((cells[:, 0] - gx[0]) / GRID_M).astype(int), 0, len(gx) - 1)
    jy = np.clip(np.round((cells[:, 1] - gy[0]) / GRID_M).astype(int), 0, len(gy) - 1)
    np.add.at(field, (jy, jx), resid)
    np.add.at(weight, (jy, jx), 1.0)
    sig = 1.5 * CELL_M / GRID_M
    f = cv2.GaussianBlur(field, (0, 0), sig) / np.maximum(cv2.GaussianBlur(weight, (0, 0), sig), 1e-6)
    conf = np.clip(cv2.GaussianBlur(weight, (0, 0), sig) / max(cv2.GaussianBlur(weight, (0, 0), sig).max(), 1e-9) * 4.0, 0, 1)
    edge = np.minimum.outer(np.minimum(np.arange(len(gy)), np.arange(len(gy))[::-1]), np.minimum(np.arange(len(gx)), np.arange(len(gx))[::-1]))
    fade = np.clip(edge / (2.0 / GRID_M), 0, 1)
    Z[np.ix_(ins_y, ins_x)] += f * conf * fade
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()].astype(np.float32)
    nx = len(xs)
    i, j = np.meshgrid(np.arange(len(ys) - 1), np.arange(nx - 1), indexing="ij")
    a = (i * nx + j).ravel()
    q = np.c_[a, a + 1, a + nx + 1, a + nx]
    faces = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]].astype(np.int32)     # the two triangles of quad k are rows k and k + len(q)
    return {"points": V, "faces": faces, "st": V[:, :2].copy(), "box": list(box)}


def heights_at(mesh: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Terrain height inside the box (bilinear on the mesh's regular grid there)."""
    x0, x1, y0, y1 = mesh["box"]
    P = mesh["points"]
    P = P[(P[:, 0] >= x0 - 1e-6) & (P[:, 0] <= x1 + 1e-6) & (P[:, 1] >= y0 - 1e-6) & (P[:, 1] <= y1 + 1e-6)]
    xs, ys = np.unique(P[:, 0]), np.unique(P[:, 1])
    Z = np.full((len(ys), len(xs)), np.nan, np.float32)
    Z[np.searchsorted(ys, P[:, 1]), np.searchsorted(xs, P[:, 0])] = P[:, 2]
    fx = np.clip(np.interp(x, xs, np.arange(len(xs))), 0, len(xs) - 1.001)
    fy = np.clip(np.interp(y, ys, np.arange(len(ys))), 0, len(ys) - 1.001)
    ix, iy = fx.astype(int), fy.astype(int)
    tx, ty = fx - ix, fy - iy
    return ((1 - tx) * (1 - ty) * Z[iy, ix] + tx * (1 - ty) * Z[iy, ix + 1] + (1 - tx) * ty * Z[iy + 1, ix] + tx * ty * Z[iy + 1, ix + 1])


# ------------------------------------------------------------------ 2. terrain appearance
def bake_orthophoto(row: str, cams: list, mesh: dict, sky: dict | None = None, plane=None) -> tuple[np.ndarray, np.ndarray]:
    """(linear RGB [h, w, 3], sample count [h, w]) of the inner box, rows from y1 down to y0 (image convention)."""
    x0, x1, y0, y1 = mesh["box"]
    w, h = int(round((x1 - x0) / TEXEL_M)), int(round((y1 - y0) / TEXEL_M))
    tx = x0 + (np.arange(w) + 0.5) * TEXEL_M
    ty = y1 - (np.arange(h) + 0.5) * TEXEL_M
    TX, TY = np.meshgrid(tx, ty)
    P = np.c_[TX.ravel(), TY.ravel(), heights_at(mesh, TX.ravel(), TY.ravel())]
    views = []
    for cam in cams[::ORTHO_STEP]:
        v = _view(row, cam, sky, plane)
        if v is None:
            continue
        near = np.hypot(P[:, 0] - cam["C"][0], P[:, 1] - cam["C"][1]) < ORTHO_RANGE_M
        idx = np.flatnonzero(near)
        u, vv, z = cameras.project(P[idx], cam)
        img, lay, rowmask = v
        H, W = lay.shape
        ok = (z > 0.3) & (u >= 0) & (u < W - 1) & (vv >= 0) & (vv < H - 1)
        idx, u, vv = idx[ok], u[ok].astype(int), vv[ok].astype(int)
        good = (lay[vv, u] == 4) & ~rowmask[vv, u]
        views.append((idx[good], img[vv[good], u[good]]))
    def accumulate(samples):
        total = np.zeros((len(P), 3), np.float64)
        count = np.zeros(len(P), np.float64)
        for idx, col in samples:
            for c in range(3):
                total[:, c] += np.bincount(idx, weights=col[:, c], minlength=len(P))
            count += np.bincount(idx, minlength=len(P))
        return total, count
    total, count = accumulate(views)
    mean = total / np.maximum(count, 1)[:, None]
    total, count2 = accumulate((idx[keep], col[keep]) for idx, col in views       # second pass: without the samples far from the first mean
                               for keep in [np.abs(col - mean[idx]).max(axis=1) < OUTLIER_LIN])
    clean = np.where(count2[:, None] > 0, total / np.maximum(count2, 1)[:, None], mean)
    log.info("%s: orthophoto %d x %d texels from %d views, %.0f %% seen", row, w, h, len(views), 100.0 * (count > 0).mean())
    return clean.reshape(h, w, 3).astype(np.float32), count.reshape(h, w)


def shadow_casters(row: str, shift: np.ndarray) -> list:
    """The row's trees (every woody organ) and posts as polylines with radii, from the first scene of
    ``SHADOW_CASTER_SCENES`` that exists, in the row frame shifted by ``shift``."""
    from ltreesim.tree import Tree
    for scene in SHADOW_CASTER_SCENES:
        p = config.scene_dir(row, scene) / "layout.json"
        if p.exists():
            break
    else:
        return []
    layout = json.loads(p.read_text())
    offset = np.asarray(shift, float) - np.asarray(layout["shift"], float)      # scene frame -> measurement frame
    root = Path(layout["trees_root"])
    out = []
    for o in layout["objects"]:
        if o.get("row") != 0:
            continue
        if o["kind"] == "tree":
            tree = Tree.load(root / o["variant"] / "tree.json")
            a = math.radians(float(o.get("yaw", 0.0)))
            rot = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
            at = np.array([o["x"], o["y"], o.get("z", 0.0)]) + offset
            for oid in tree.woody():
                out.append((tree.pts(oid) @ rot.T + at, tree.r(oid)))
        elif o["kind"] == "pole":           # an upright post of the layout's height, or an anchor along its measured direction
            base = np.array([o["x"], o["y"], o.get("z", 0.0)]) + offset
            direction = np.asarray(o.get("direction") or [0.0, 0.0, 1.0], float)
            top = base + direction * float(o.get("length") or layout["post_height_m"])
            out.append((np.stack([base, top]), np.full(2, float(o.get("radius") or 0.5 * layout["post_diameter_m"]))))
    return out


def cast_shadow_prior(mesh: dict, casters: list, sun: dict) -> np.ndarray:
    """Where the casters' shadows fall on the ground under ``sun``, as a texel mask of the orthophoto: each polyline
    projected along the sun's rays onto z = 0 and drawn as wide as the organ plus ``SHADOW_SOFT_TEXELS`` on each side."""
    x0, x1, y0, y1 = mesh["box"]
    w, h = int(round((x1 - x0) / TEXEL_M)), int(round((y1 - y0) / TEXEL_M))
    mask = np.zeros((h, w), np.uint8)
    az, el = math.radians(float(sun["azimuth_deg"])), math.radians(max(float(sun["elevation_deg"]), 2.0))
    d = np.array([math.cos(az), math.sin(az)]) / math.tan(el)      # the shadow of a point lies away from the sun
    for pts, r in casters:
        z = np.maximum(pts[:, 2], 0.0)
        s = pts[:, :2] - z[:, None] * d[None, :]
        c = np.c_[(s[:, 0] - x0) / TEXEL_M, (y1 - s[:, 1]) / TEXEL_M]
        for i in range(len(c) - 1):
            thick = int(math.ceil(2.0 * float(max(r[i], r[i + 1])) / TEXEL_M)) + 2 * SHADOW_SOFT_TEXELS
            cv2.line(mask, tuple(np.round(c[i]).astype(int)), tuple(np.round(c[i + 1]).astype(int)), 1, thick)
    return mask > 0


def chroma_classes(ortho: np.ndarray, seen: np.ndarray, k: int = 3, seed: int = 0) -> np.ndarray:
    """The seen texels clustered by chromaticity (k-means on rgb / (r+g+b)), -1 elsewhere: a shadow stays in its surface's class."""
    lab = np.full(seen.shape, -1, np.int32)
    idx = np.flatnonzero(seen)
    if len(idx) < 100:
        return lab
    rgb = ortho.reshape(-1, 3)[idx]
    chroma = (rgb / np.maximum(rgb.sum(axis=1, keepdims=True), 1e-4)).astype(np.float32)
    cv2.setRNGSeed(seed)
    _, labels, _ = cv2.kmeans(chroma, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-4), 3, cv2.KMEANS_PP_CENTERS)
    lab.reshape(-1)[idx] = labels.ravel()
    return lab


def _class_reference(values: np.ndarray, lit: np.ndarray, classes: np.ndarray, k: int):
    """Per texel, the mean of ``values`` over the lit texels of its chroma class: a k x k window, then 3k, then the class
    as a whole. ``values`` is [h, w] or [h, w, 3]."""
    out = np.zeros_like(values, dtype=np.float32)
    vals = values[..., None] if values.ndim == 2 else values
    for c in np.unique(classes[classes >= 0]):
        on = lit & (classes == c)
        if not on.any():
            continue
        g = vals[on].mean(axis=0)
        ref = np.broadcast_to(g, vals.shape).astype(np.float32)
        for kk in (3 * k, k):           # the finer window overrides where it has enough lit texels
            w = cv2.blur(on.astype(np.float32), (kk, kk))
            m = cv2.blur(np.where(on[..., None], vals, 0).astype(np.float32), (kk, kk)).reshape(vals.shape) / np.maximum(w, 1e-6)[..., None]
            ref = np.where((w > 0.05)[..., None], m, ref)
        sel = classes == c
        out[sel] = ref[sel].reshape(-1, vals.shape[-1]) if values.ndim == 3 else ref[sel][:, 0]
    return out


def shadow_mask(ortho: np.ndarray, seen: np.ndarray, ratio: float = SHADOW_RATIO, prior: np.ndarray | None = None,
                classes: np.ndarray | None = None) -> np.ndarray:
    """Cast shadows in the orthophoto: texels darker than ``ratio`` of the lit texels of their chroma class around them
    (``SHADOW_WINDOW_M``), or than ``SHADOW_PRIOR_RATIO`` of them where a post or a tree casts its shadow by geometry
    (``prior``). The lit texels are found first with a plain local-mean rule."""
    lum = np.log(np.maximum(ortho @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-4)).astype(np.float32)
    k = int(round(SHADOW_WINDOW_M / TEXEL_M)) | 1
    classes = chroma_classes(ortho, seen) if classes is None else classes
    w = cv2.blur(seen.astype(np.float32), (k, k))
    local = cv2.blur(np.where(seen, lum, 0).astype(np.float32), (k, k)) / np.maximum(w, 1e-6)
    strict = seen & (lum < local + np.log(ratio))
    lit = seen & ~cv2.dilate(strict.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if prior is not None:
        lit &= ~prior
    ref = _class_reference(lum, lit, classes, k)
    thresh = np.full(seen.shape, np.log(ratio), np.float32)
    if prior is not None:
        thresh[prior] = np.log(SHADOW_PRIOR_RATIO)
    shadow = seen & (lum < ref + thresh)
    return cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def sun_of(mode: str, azimuth_deg: float | None = None, elevation_deg: float | None = None) -> dict | None:
    """The sun under the hypotheses: a fixed direction (``fixed``, the agent's), or none (``none``: an overcast sky)."""
    if mode == "fixed" and azimuth_deg is not None and elevation_deg is not None:
        return {"azimuth_deg": float(azimuth_deg) % 360.0, "elevation_deg": float(elevation_deg), "source": "agent"}
    return None


def remove_shadows(ortho: np.ndarray, seen: np.ndarray, ratio: float = SHADOW_RATIO, prior: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Cast shadows lifted out of the orthophoto: each shadow texel is scaled, per channel, by the ratio of the lit to the
    shadowed texels of its chroma class around it (``_class_reference``). Returns (orthophoto, shadow fraction)."""
    classes = chroma_classes(ortho, seen)
    shadow = shadow_mask(ortho, seen, ratio, prior, classes)
    lit = seen & ~cv2.dilate(shadow.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if shadow.sum() < 100 or lit.sum() < 100:
        return ortho, 0.0
    k = int(round(SHADOW_WINDOW_M / TEXEL_M)) | 1
    lit_c = _class_reference(ortho, lit, classes, k)
    sh_c = _class_reference(ortho, shadow, classes, k)
    gain = np.clip(lit_c / np.maximum(sh_c, 1e-4), 1.0, GAIN_MAX_SHADOW)
    soft = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 1.5)[..., None]
    out = ortho * (1.0 + soft * (gain - 1.0))
    out = np.where(soft > 0.5, np.minimum(out, lit_c), out)        # a lifted texel ends no brighter than the lit ground around it
    return out.astype(np.float32), float(shadow.sum() / max(seen.sum(), 1))


def finish_textures(ortho: np.ndarray, count: np.ndarray, shadow_removal: bool = True,
                    shadow_ratio: float = SHADOW_RATIO, prior: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """(orthophoto 8-bit, mean linear colour, shadow fraction removed): unseen texels carry the mean colour."""
    seen = count > 0
    if seen.mean() < 0.005:        # nothing photographed as ground: a flat neutral texture rather than black
        ortho = np.full_like(ortho, 0.25)
        seen = np.ones(seen.shape, bool)
        log.warning("orthophoto: under 0.5 %% of the box was seen as ground; a flat neutral texture is used")
    ortho, shadow_frac = remove_shadows(ortho, seen, shadow_ratio, prior) if shadow_removal else (ortho, 0.0)
    mean_lin = ortho[seen].mean(axis=0) if seen.any() else np.array([0.2, 0.18, 0.12])
    ortho = np.where(seen[..., None], ortho, mean_lin[None, None])
    return to_srgb8(ortho), mean_lin, shadow_frac


# ------------------------------------------------------------------ 2b. ground layers: colour classes of the orthophoto


def ground_classes(ortho_lin: np.ndarray, seen: np.ndarray, k: int = 3, seed: int = 0) -> dict:
    """``k`` colour classes of the seen texels (k-means in linear RGB): the class map (-1 unseen), and per class its mean
    colour, share of the seen ground, luminance and coherence (the share of the class in its largest connected patch).
    ``contrast`` is the luminance ratio of the brightest to the darkest class."""
    pts = ortho_lin[seen].reshape(-1, 3).astype(np.float32)
    k = int(max(2, min(k, 6)))
    if len(pts) < 50 * k:        # too little photographed ground to classify: one class
        labels = np.where(seen, 0, -1).astype(np.int32)
        mean = pts.mean(axis=0) if len(pts) else np.array([0.25, 0.25, 0.25], np.float32)
        return {"k": 1, "labels": labels, "contrast": 1.0,
                "classes": [{"id": 0, "fraction": 1.0 if len(pts) else 0.0, "mean_rgb_lin": [round(float(v), 4) for v in mean],
                             "mean_srgb": to_srgb8(mean[None, None]).ravel()[::-1].tolist(), "luminance": round(float(mean @ np.array([0.2126, 0.7152, 0.0722])), 4),
                             "coherence": 1.0, "patches": 1}]}
    rng = np.random.default_rng(seed)
    sample = pts[rng.choice(len(pts), min(len(pts), 200000), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    cv2.setRNGSeed(seed)                # k-means++ draws from cv2's own generator: the same classes on every run
    _, _, centres = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lum = centres @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    order = np.argsort(-lum)                   # class 0 is the brightest
    centres = centres[order]
    d = ((ortho_lin[..., None, :] - centres[None, None]) ** 2).sum(axis=-1)
    labels = np.where(seen, d.argmin(axis=-1), -1).astype(np.int32)
    # a majority vote over 0.2 m removes speckle
    win = int(round(0.2 / TEXEL_M)) | 1
    votes = np.stack([cv2.blur((labels == c).astype(np.float32), (win, win)) for c in range(k)], axis=-1)
    labels = np.where(seen, votes.argmax(axis=-1), -1).astype(np.int32)
    classes = []
    for c in range(k):
        m = labels == c
        n = int(m.sum())
        if n == 0:
            classes.append({"id": c, "fraction": 0.0, "mean_rgb_lin": centres[c].tolist(), "mean_srgb": to_srgb8(centres[c][None, None]).ravel()[::-1].tolist(), "coherence": 0.0}); continue
        n_comp, comp, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if n_comp > 1 else 0
        classes.append({"id": c, "fraction": round(n / max(int(seen.sum()), 1), 4), "mean_rgb_lin": [round(float(v), 4) for v in ortho_lin[m].mean(axis=0)],
                        "mean_srgb": to_srgb8(ortho_lin[m].mean(axis=0)[None, None]).ravel()[::-1].tolist(), "luminance": round(float(lum[order][c]), 4),
                        "coherence": round(largest / n, 3), "patches": int(n_comp - 1)})
    lums = [c["luminance"] for c in classes if c["fraction"] > 0]
    return {"k": k, "labels": labels, "classes": classes, "contrast": round(max(lums) / max(min(lums), 1e-4), 2) if lums else 1.0}


def class_preview(ortho_bgr8: np.ndarray, labels: np.ndarray, classes: list) -> np.ndarray:
    """The orthophoto beside its class map (one fixed colour per class, unseen black), each class numbered."""
    palette = np.array([[0, 0, 0]] + [[255, 90, 90], [90, 200, 255], [90, 220, 90], [230, 200, 60], [200, 90, 230], [90, 230, 230]][:len(classes)], np.uint8)
    vis = palette[np.clip(labels + 1, 0, len(classes))]
    for c in classes:
        m = labels == c["id"]
        if m.any():
            ys, xs = np.nonzero(m)
            j = len(ys) // 2
            cv2.putText(vis, str(c["id"]), (int(xs[j]), int(ys[j])), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 4)
    return np.concatenate([ortho_bgr8, np.full((ortho_bgr8.shape[0], 8, 3), 255, np.uint8), vis[..., ::-1]], axis=1)


def face_layers(mesh: dict, masks: list, base: int) -> np.ndarray:
    """The layer index of every terrain face: the mask set at the face's centre (texels of the orthophoto, rows from
    y1 down). It is ``base`` where none is, and everywhere beyond the box."""
    x0, x1, y0, y1 = mesh["box"]
    c = mesh["points"][mesh["faces"]].mean(axis=1)
    col = ((c[:, 0] - x0) / TEXEL_M).astype(int)
    row = ((y1 - c[:, 1]) / TEXEL_M).astype(int)
    h, w = masks[0].shape
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    out = np.full(len(c), base, np.int32)
    for i, m in enumerate(masks):
        hit = inside.copy()
        hit[inside] = m[row[inside], col[inside]]
        out[hit] = i
    return out


def set_layers(row: str, rec: dict, labels: np.ndarray, layers: list) -> dict:
    """Write the ground layers the agent declares (none: one layer of the whole ground): a texel mask per layer
    (``background/layers/<name>.png``), the layer of every terrain face (``face_layer`` in ``terrain.npz``) and the
    record's ``layers``. A declaration is refused whole, with nothing written, when a layer has no fully photographed
    window for the material extraction (``material.layer_window``)."""
    from ml_tuning import material
    if not layers:
        layers = [{"name": "ground", "kind": "ground", "classes": sorted(int(c) for c in np.unique(labels) if c >= 0)}]
    ortho = cv2.imread(rec["ortho"])
    k_open = np.ones((5, 5), np.uint8)
    checked, names = [], set()
    for i, lay in enumerate(layers):            # first pass: nothing written
        name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(lay.get("name", "")).strip().lower()).strip("_") or f"layer_{i}"
        while name in names:
            name += "_"
        names.add(name)
        mask = np.isin(labels, [int(c) for c in lay.get("classes", [])])
        mask = cv2.morphologyEx(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_open) > 0
        try:
            _, _, window_m = material.layer_window(ortho, mask)      # raises when the layer has no window the extractor can use
        except RuntimeError as exc:
            raise RuntimeError(f"layer {name!r}: {exc}; merge it into another layer or drop it") from exc
        checked.append((name, lay, mask, window_m))
    d = out_dir(row) / "layers"
    d.mkdir(exist_ok=True)
    for f in d.iterdir():                       # second pass: the folder is cleared, then written
        f.unlink()
    out, masks = [], []
    for name, lay, mask, window_m in checked:
        cv2.imwrite(str(d / f"{name}.png"), (mask * 255).astype(np.uint8))
        out.append({"name": name, "kind": lay.get("kind", "cover"), "classes": [int(c) for c in lay.get("classes", [])], "note": lay.get("note"),
                    "fraction": round(float(mask.mean()), 4), "window_m": window_m, "roughness": float(lay.get("roughness", 0.9)), "specular": float(lay.get("specular", 0.05)),
                    "mask": str(d / f"{name}.png")})
        masks.append(mask)
    base = next((i for i, lay in enumerate(out) if lay["kind"] == "ground"), int(np.argmax([lay["fraction"] for lay in out])))
    out[base]["kind"] = "ground"
    rec["layers"] = out
    record_path(row).write_text(json.dumps(rec, indent=1))
    data = dict(np.load(rec["terrain"]))
    mesh = {"points": data["points"], "faces": data["faces"], "box": data["box"].tolist()}
    data["face_layer"] = face_layers(mesh, masks, base)
    np.savez(rec["terrain"], **data)
    rec.pop("ground_albedo", None)      # the tune stage writes it once the materials exist
    record_path(row).write_text(json.dumps(rec, indent=1))
    return rec


FEATHER_TEXELS = 8      #: the seam between the photographed texels and the filled ones is blended over this width


def dominant_layer(layers: list) -> int:
    """The layer covering most of the photographed ground: it continues beyond the box and where no frame saw the ground."""
    return int(np.argmax([float(lay.get("fraction") or 0.0) for lay in layers])) if layers else 0


def tiled_albedo(lay: dict, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """A ground layer's extracted albedo (BGR, float32) over the texels at ``xs`` (columns) and ``ys`` (rows), in metres:
    tiled at the material's size, as the composer tiles it on the terrain beyond the box."""
    alb = cv2.imread(lay["material"]["files"]["albedo"])
    tile = float(lay["material"].get("tile_m") or 2.56)
    n = max(int(round(tile / TEXEL_M)), 8)
    alb = cv2.GaussianBlur(cv2.resize(alb, (n, n), interpolation=cv2.INTER_AREA), (0, 0), 1.5)   # at the orthophoto's texel size, its speckle softened
    u = ((xs / tile) % 1.0 * alb.shape[1]).astype(int).clip(0, alb.shape[1] - 1)
    v = (((-ys) / tile) % 1.0 * alb.shape[0]).astype(int).clip(0, alb.shape[0] - 1)     # image rows run down the row's y
    return alb[v[:, None], u[None, :]].astype(np.float32)


def ground_albedo(rec: dict, masks: list, base: int) -> Path:
    """``background/ground_albedo.png``, the ground texture the composer lays over the inner box: the orthophoto where a
    frame saw the ground, each layer's extracted albedo tiled at its size elsewhere, blended over ``FEATHER_TEXELS``."""
    ortho = cv2.imread(rec["ortho"]).astype(np.float32)
    seen = cv2.imread(rec["seen"], cv2.IMREAD_GRAYSCALE) > 0
    h, w = seen.shape
    x0, x1, y0, y1 = rec["ground"]["box"]
    xs = x0 + (np.arange(w) + 0.5) * TEXEL_M
    ys = y1 - (np.arange(h) + 0.5) * TEXEL_M
    fill = np.zeros_like(ortho)
    outer = dominant_layer(rec["layers"])
    owner = np.full((h, w), outer, np.int32)       # texels no layer claims take the dominant layer
    for i, m in enumerate(masks):
        if i != outer:
            owner[m] = i
    for i, lay in enumerate(rec["layers"]):
        on = owner == i
        if not on.any():
            continue
        fill[on] = tiled_albedo(lay, xs, ys)[on]
    k = 2 * FEATHER_TEXELS + 1
    weight = cv2.blur(seen.astype(np.float32), (k, k))[..., None]      # 1 inside the photographed ground, 0 in the fill, soft between
    out = np.where(seen[..., None], weight * ortho + (1.0 - weight) * fill, fill)
    p = out_dir(_row_from_rec(rec)) / "ground_albedo.png"
    cv2.imwrite(str(p), np.clip(out, 0, 255).astype(np.uint8))
    return p


def _row_from_rec(rec: dict) -> str:
    """The row a record belongs to, from the path of its orthophoto (``outputs/<row>/background/ortho.png``)."""
    return Path(rec["ortho"]).resolve().parent.parent.name


# ------------------------------------------------------------------ 3. sky and far horizon
def ray_dirs(cam: dict) -> np.ndarray:
    """World direction of every pixel of a camera [H, W, 3] (unit)."""
    W, H = cam["size"]
    K = np.asarray(cam["K"], float)
    R = np.asarray(cam["R_wc"], float)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def texel_elevation(h: int = ENV_H) -> np.ndarray:
    return np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi


def sky_profile(row: str, cams: list, band_deg=BAND_DEG, sky_rule: dict | None = None, plane=None, pairs: dict | None = None) -> tuple[np.ndarray, dict]:
    """The sky's colour per elevation row of the map [ENV_H, 3] (NaN below the horizon) and its statistics: the mean of the
    sky pixels, the median of the far band where ``band_deg`` keeps one. Elevations no frame saw are interpolated."""
    lo, hi = band_deg
    sky_sum, sky_n = np.zeros((ENV_H, 3)), np.zeros(ENV_H)
    band = [[] for _ in range(ENV_H)]
    n_views = 0
    for cam in cams:
        v = _view(row, cam, sky_rule, plane)
        if v is None:
            continue
        img, lay, rowmask = v
        el = np.degrees(np.arcsin(np.clip(ray_dirs(cam)[..., 2], -1, 1)))
        r = np.clip(((90.0 - el) / 180.0 * ENV_H).astype(int), 0, ENV_H - 1)
        sky = lay == 1
        np.add.at(sky_sum, r[sky], img[sky])
        np.add.at(sky_n, r[sky], 1.0)
        far = (lay != 1) & ~rowmask & (el > lo) & (el < hi)      # the distant backdrop: neither sky nor the row ...
        pair = pairs.get(cam["frame"]) if pairs else None
        if pair is not None:                                       # ... and beyond the stereo's reach, not the next rows
            depth = recon.stereo_depth(Path(pair["pair_dir"]), pair["baseline_m"], size=(lay.shape[1], lay.shape[0]))
            far &= ~(depth < BAND_FAR_M)
        for rr, rgb in zip(r[far], img[far]):
            band[rr].append(rgb)
        n_views += 1
    elev = np.degrees(texel_elevation())
    prof = np.full((ENV_H, 3), np.nan, np.float32)
    seen = sky_n >= SKY_MIN_PIXELS
    prof[seen] = sky_sum[seen] / sky_n[seen, None]
    band_rows = [rr for rr, s in enumerate(band) if len(s) >= SKY_MIN_PIXELS]
    for rr in band_rows:
        prof[rr] = np.median(np.array(band[rr]), axis=0)
    known = ~np.isnan(prof[:, 0])
    above = elev >= 0
    if known[above].any():          # elevations the frames did not see: interpolated between the seen ones
        for k in range(3):
            prof[above, k] = np.interp(elev[above], elev[above & known][::-1], prof[above & known, k][::-1])
    stats = {"views": n_views, "sky_pixels": int(sky_n.sum()), "sky_rows": int(seen.sum()), "band_rows": len(band_rows)}
    log.info("%s: sky map from %d views: %d sky pixels on %d elevation rows, %d far-band rows", row, n_views, stats["sky_pixels"], stats["sky_rows"], len(band_rows))
    return prof, stats


def environment_map(sky_profile: np.ndarray, ground_lin: np.ndarray, stats: dict) -> tuple[np.ndarray, dict]:
    """The lat-long map from the sky profile (one colour per elevation row, NaN below the horizon) over the ground colour."""
    prof = sky_profile.copy()
    prof[np.degrees(texel_elevation()) < 0] = ground_lin
    prof = cv2.GaussianBlur(prof[:, None, :], (0, 0), 3)[:, 0]
    env = np.broadcast_to(prof[:, None, :], (ENV_H, ENV_W, 3)).copy()
    stats = dict(stats, zenith_rgb=[round(float(c), 4) for c in prof[0]], horizon_rgb=[round(float(c), 4) for c in prof[ENV_H // 2 - 2]])
    return env.astype(np.float32), stats


# ------------------------------------------------------------------ measure
#: In-process cache of the slow measurements (terrain, orthophoto, sky profile), keyed by the hypotheses they depend on.
_CACHE: dict = {}


def _key(*parts) -> str:
    return json.dumps(parts, sort_keys=True, default=str)


def _baked(row: str, scene: str | None, cams: list, shift: np.ndarray, prm: dict) -> tuple:
    """(ground, box, mesh, orthophoto, sample count), cached: the terrain per row and scene, the bake also per sky rule."""
    k_ground = _key("ground", row, scene)
    if k_ground not in _CACHE:
        ground = measure_ground(row, shift)
        box = inner_box(row, shift, cams, ground)
        _CACHE[k_ground] = (ground, box, terrain_mesh(ground, box))
    ground, box, mesh = _CACHE[k_ground]
    k_bake = _key("bake", row, scene, prm["sky"])
    if k_bake not in _CACHE:
        _CACHE[k_bake] = bake_orthophoto(row, cams, mesh, prm["sky"], ground["plane"])
    else:
        log.info("%s: orthophoto kept (same ground and sky hypotheses)", row)
    ortho, count = _CACHE[k_bake]
    return ground, box, mesh, ortho.copy(), count.copy()


def _sky(row: str, scene: str | None, cams: list, prm: dict, plane) -> tuple:
    """The sky profile (``sky_profile``) under the sky rule, band and ground plane, cached like the bake."""
    k = _key("sky", row, scene, prm["sky"], prm["band_deg"])
    if k not in _CACHE:
        _CACHE[k] = sky_profile(row, cams, prm["band_deg"], prm["sky"], plane, pairs=_pairs(row, scene))
    prof, stats = _CACHE[k]
    return prof.copy(), dict(stats)


def measure(row: str, scene: str | None = None, force: bool = False, params: dict | None = None) -> dict:
    """Measure terrain, orthophoto, sky map and sun under ``params`` (``DEFAULT_PARAMS`` merged) in the row frame (``scene``
    None: the reconstruction's cameras) and write the record. The composer shifts it into the scene."""
    rec = load(row)
    if rec and not force and params is None:
        return rec
    prm = merged_params(params)
    cams, shift = _frames(row, scene)
    d = out_dir(row)
    from argo import layers
    layers.ensure(row, scene)
    ground, box, mesh, ortho, count = _baked(row, scene, cams, shift, prm)
    np.savez(d / "terrain.npz", points=mesh["points"], faces=mesh["faces"], st=mesh["st"], box=np.array(box))
    seen = count > 0
    sun = sun_of(prm["sun"]["mode"], prm["sun"].get("azimuth_deg"), prm["sun"].get("elevation_deg"))
    prior = cast_shadow_prior(mesh, shadow_casters(row, shift), sun) if sun else None
    shadow = shadow_mask(ortho, seen, prm["shadow_ratio"], prior)
    cv2.imwrite(str(d / "shadow_mask.png"), (shadow * 255).astype(np.uint8))
    img, ground_lin, shadow_frac = finish_textures(ortho, count, prm["shadow_removal"], prm["shadow_ratio"], prior)
    cv2.imwrite(str(d / "ortho.png"), img)
    cv2.imwrite(str(d / "seen.png"), (seen * 255).astype(np.uint8))     # the texels a frame photographed
    prof, prof_stats = _sky(row, scene, cams, prm, ground["plane"])
    env, env_stats = environment_map(prof, ground_lin, prof_stats)
    cv2.imwrite(str(d / "sky.hdr"), env[..., ::-1])
    rec = {"frame": "row", "params": prm, "terrain": str(d / "terrain.npz"), "ortho": str(d / "ortho.png"),
           "shadow_mask": str(d / "shadow_mask.png"), "seen": str(d / "seen.png"),
           "sky": str(d / "sky.hdr"), "dome_intensity": float(DOME_INTENSITY), "sky_gain": [1.0, 1.0, 1.0],
           "ground_gain": [1.0, 1.0, 1.0], "sun": sun, "sun_intensity": SUN_INTENSITY if sun else 0.0, "layers": None,
           "ground": {"plane": ground["plane"], "cells": len(ground["cells"]), "rms_m": round(ground["rms_m"], 4), "outlier_cells": ground["outlier_cells"],
                      "box": box, "mean_rgb": [round(float(c), 4) for c in ground_lin],
                      "seen_fraction": round(float((count > 0).mean()), 3), "shadow_fraction": round(float(shadow.mean()), 3),
                      "shadow_removed_fraction": round(shadow_frac, 3)},
           "environment": env_stats, "refinement": None}
    record_path(row).write_text(json.dumps(rec, indent=1))
    return rec


# ------------------------------------------------------------------ refine
def region_means(row: str, cam: dict, render_dir: Path, sky: dict | None = None, plane=None) -> dict | None:
    """Mean linear colour of the photo and the render over the sky and the ground regions of one camera. ``plane`` is in
    the camera's frame (``plane_in`` for a scene camera)."""
    v = _view(row, cam, sky, plane)
    rgb = cv2.imread(str(render_dir / f"{cam['name']}_rgb.png"))
    seg = cv2.imread(str(render_dir / f"{cam['name']}_seg.png"), cv2.IMREAD_UNCHANGED)
    meta = render_dir / f"{cam['name']}_seg.json"
    if v is None or rgb is None or seg is None or not meta.exists():
        return None
    img, lay, rowmask = v
    labels = {int(k): val.get("class", "") for k, val in json.loads(meta.read_text())["idToLabels"].items()}
    seg = seg if seg.ndim == 2 else seg[..., 0]
    if seg.shape != lay.shape:
        seg = cv2.resize(seg, (lay.shape[1], lay.shape[0]), interpolation=cv2.INTER_NEAREST)
    region = {name: np.isin(seg, [k for k, c in labels.items() if c == cls]) for name, cls in (("sky", "BACKGROUND"), ("ground", "ground"))}
    rend = to_linear(cv2.resize(rgb, (lay.shape[1], lay.shape[0])))
    out = {}
    photo_ground = (lay == 4) & ~rowmask
    for name, m in (("sky", (lay == 1) & region["sky"]), ("ground", photo_ground & region["ground"])):
        if m.sum() > 500:
            out[name] = (img[m].mean(axis=0), rend[m].mean(axis=0), int(m.sum()))
    m = photo_ground & region["ground"]
    cp, cr = lit_shadow_ratio(img, m), lit_shadow_ratio(rend, m)
    if cp and cr:
        out["contrast"] = (cp, cr)
    return out


def lit_shadow_ratio(lin: np.ndarray, mask: np.ndarray, window: int = 41) -> float | None:
    """Mean luminance of the sunlit over the shadowed pixels of ``mask``: 1 + sun / sky irradiance, whatever the albedo."""
    lum = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    w = cv2.blur(mask.astype(np.float32), (window, window))
    local = cv2.blur(np.where(mask, lum, 0).astype(np.float32), (window, window)) / np.maximum(w, 1e-6)
    shadow = mask & (lum < SHADOW_RATIO * local)
    lit = mask & (lum > local)
    if shadow.sum() < 200 or lit.sum() < 200:
        return None
    return float(lum[lit].mean() / max(lum[shadow].mean(), 1e-5))


def refine(row: str, scene: str = config.FINAL_SCENE, steps: int = REFINE_STEPS, views: int = REFINE_VIEWS, name: str = DEFAULT) -> dict:
    """Fit the sky and ground gains and the sun strength of the background ``name`` by rendering ``views`` frames of ``scene`` per step."""
    from argo import render, scene as scene_mod
    rec = load(row, name)
    if rec is None:
        rec = measure(row, scene)
    cams, shift = _frames(row, scene)
    pick = [cams[int(i)] for i in np.linspace(0, len(cams) - 1, min(views, len(cams))).round()]
    names = [c["name"] for c in pick]
    render_dir = render.agent_renders(row, scene)
    history = []
    best = None
    for step in range(steps + 1):
        attach(row, scene, rec)
        scene_mod.compose(row, scene)
        render.render(row, kinds=("frame",), names=names, every=1, scene=scene, force=True, renders_dir=render_dir)
        ratios = {"sky": [], "ground": [], "contrast": []}
        for cam in pick:
            m = region_means(row, cam, render_dir, rec.get("params", {}).get("sky"), plane_in(rec, shift)) or {}
            for region in GAINS:
                if region in m:
                    photo, rend, _ = m[region]
                    ratios[region].append((photo + 1e-4) / (rend + 1e-4))
            if "contrast" in m:      # sun / sky irradiance: (lit / shadow - 1) of the photo over the render's
                cp, cr = m["contrast"]
                ratios["contrast"].append(np.array([max(cp - 1.0, 0.05) / max(cr - 1.0, 0.05)]))
        err = {k: float(np.mean(np.abs(np.log(np.array(v))))) if v else float("nan") for k, v in ratios.items()}
        total = float(np.nanmean(list(err.values())))
        gains = {k: (list(rec[k]) if isinstance(rec[k], list) else rec[k]) for k in list(GAINS.values()) + ["sun_intensity"]}
        history.append(dict(step=step, error=err, mean_abs_log_ratio=total, **gains))
        log.info("%s background step %d: gains %s -> |log photo/render| %s", row, step,
                 {k: np.round(v, 3).tolist() for k, v in gains.items()}, {k: round(v, 3) for k, v in err.items()})
        if best is None or total < best[0]:
            best = (total, gains)
        elif step > 0:
            break   # the step made it worse: stop, keep the best
        if step == steps:
            break
        bounds = GAIN_BOUNDS
        if ratios["contrast"] and rec.get("sun_intensity"):
            # The sun first. The ground gains follow with the same step's ratio.
            r = float(np.exp(np.mean(np.log(np.array(ratios["contrast"])))))
            new_sun = float(np.clip(rec["sun_intensity"] * r ** DAMPING, SUN_INTENSITY * bounds[0], SUN_INTENSITY * bounds[1]))
            rec["sun_intensity"] = round(new_sun, 1)
        for region, key in GAINS.items():
            if ratios[region]:
                r = np.exp(np.mean(np.log(np.array(ratios[region])), axis=0))
                rec[key] = np.clip(np.asarray(rec[key]) * r ** DAMPING, *bounds).round(4).tolist()
    rec.update(best[1])
    rec["refinement"] = {"views": names, "history": history, "kept_error": best[0]}
    record_path(row, name).write_text(json.dumps(rec, indent=1))
    attach(row, scene, rec)
    scene_mod.compose(row, scene)
    return rec


def attach(row: str, scene: str, rec: dict) -> None:
    """Write the background record and the foreground's appearance into the scene's layout, where the composer reads them."""
    p = config.scene_dir(row, scene) / "layout.json"
    layout = json.loads(p.read_text())
    layout["background"] = rec
    layout["foreground"] = load_appearance(row)
    p.write_text(json.dumps(layout, indent=1))



# ------------------------------------------------------------------ generative
def generative_terrain(row: str, name: str) -> tuple[str, list]:
    """The terrain a generative background stands on: the measured background's mesh and ground layers when there is one
    (the same ground, the materials replaced), else a mesh from the cloud under the default hypotheses with one layer.
    Returns ``(terrain path, layers without materials)``."""
    measured = load(row)
    if measured and measured.get("layers") and Path(measured["terrain"]).exists():
        layers = [{k: lay.get(k) for k in ("name", "kind", "fraction", "note")} for lay in measured["layers"]]
        return measured["terrain"], layers
    d = out_dir(row)
    path = d / f"{name}_terrain.npz"
    if not path.exists():
        cams, shift = _frames(row, None)
        ground = measure_ground(row, shift)
        mesh = terrain_mesh(ground, inner_box(row, shift, cams, ground))
        np.savez(path, points=mesh["points"], faces=mesh["faces"], st=mesh["st"], box=np.array(mesh["box"]), face_layer=np.zeros(len(mesh["faces"]), np.int32))
    return str(path), [{"name": "ground", "kind": "ground", "fraction": 1.0, "note": None}]


def generative(row: str, name: str, request: str, sky: str, ground: str, layer_grounds: dict | None = None, sun: dict | None = None,
               sun_intensity: float | None = None, dome_intensity: float | None = None) -> dict:
    """A background record from Poly Haven: the row's terrain with the texture ``ground`` on every layer (``layer_grounds``
    names another per layer), the HDRI ``sky`` on the dome (both downloaded once), a sun (None: where the map has one).
    Written to ``background/<name>.json``."""
    from reasoning.background import library
    config.check_background_name(name)
    skies, grounds = library.skies(), library.grounds()
    if sky not in skies:
        raise KeyError(f"unknown sky {sky!r}")
    if ground not in grounds or any(g not in grounds for g in (layer_grounds or {}).values()):
        raise KeyError("unknown ground texture; library.search lists Poly Haven's")
    terrain, layers = generative_terrain(row, name)
    for lay in layers:
        mat = library.fetch_ground((layer_grounds or {}).get(lay["name"], ground))
        lay.update(material={**{k: mat[k] for k in ("files", "tile_m", "roughness_mean", "source")}, "url": mat.get("url")}, roughness=mat["roughness_mean"], specular=mat["specular"])
    measured = load(row)
    if sun is None:
        found = library.sun_from_hdri(sky)
        sun = {k: found[k] for k in ("azimuth_deg", "elevation_deg", "source")} if found else None
    if sun_intensity is None:
        sun_intensity = SUN_INTENSITY if sun else 0.0
    rec = {"frame": "row", "mode": "generative", "name": name, "request": request, "terrain": terrain,
           "sky": str(library.fetch_sky(sky)), "sky_name": sky, "sky_tags": skies[sky]["attributes"], "sky_url": library.asset_url(sky),
           "credit": library.CREDIT,            # Poly Haven's terms require a visible credit
           "dome_intensity": float(dome_intensity if dome_intensity is not None else DOME_INTENSITY),
           "sky_gain": [1.0, 1.0, 1.0], "ground_gain": [1.0, 1.0, 1.0], "sun": sun, "sun_intensity": float(sun_intensity),
           "layers": layers, "ground_material": ground, "layer_grounds": layer_grounds or {},
           "ground": {"plane": (measured or {}).get("ground", {}).get("plane")}, "refinement": None}
    record_path(row, name).write_text(json.dumps(rec, indent=1))
    return rec
