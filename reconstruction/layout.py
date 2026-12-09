"""The row layout measured from the fused cloud.

The cloud is straightened and the row line found, and the candidates for trees, posts and wires and the metric scale are
measured. A peak along the row is a column here. Anchors, per-tree statistics, the irrigation line and the distance to
the next row are measured too.

Nothing here decides. ``prepare`` and ``measure`` give the candidates. The foreground agent labels them, sets the scale
and chooses the wires. ``assemble`` turns its decisions into objects with geometry and pose. ``finalize`` writes
``fused/cloud.ply`` (metres, row line at y = 0, first tree at x = 0), ``sfm/frame.json`` and ``fused/layout.json``.
``HYPOTHESES`` holds what the measurement assumes.
"""

from __future__ import annotations

import json
import logging

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import config, sfm, treestats
from .fuse import ROUGH_CAMERA_HEIGHT_M
from .geometry import read_ply_xyzrgb, unbend, write_ply

log = logging.getLogger("reconstruction.layout")

MIN_TREE_SPACING_M = 0.6    #: default of ``column_candidates``: two columns closer than this along the row are one
BAND_HALF_WIDTH_M = 0.35       # across-row half width of the trellis band
TREE_HALF_WIDTH_M = 1.1        # across-row half width of the points assigned to trees
POST_MAX_SATURATION = 0.075    # points with a lower colour saturation are grey: weathered posts, not bark

#: What the measurement assumes. Every value can be overridden per capture (``hypotheses(hyp)``).
HYPOTHESES = {
    "camera_height_m": ROUGH_CAMERA_HEIGHT_M,   # the rough scale before the posts set the metric one
    "post_height_m": config.POST_HEIGHT_M,      # the metric reference
    "scale_m_per_unit": None,                   # given instead of measured
    "post_max_saturation": POST_MAX_SATURATION, "min_column_spacing_m": 0.3, "band_half_width_m": BAND_HALF_WIDTH_M,
    "wire_z_range_m": [0.4, 3.3], "max_wires": 4,          # wires hang no higher than the post tops (``detect_wires``)
}


def hypotheses(hyp: dict | None) -> dict:
    out = dict(HYPOTHESES)
    out.update({k: v for k, v in (hyp or {}).items() if v is not None})
    return out


def _hist_peaks(values, bins, smooth=1.0, min_prom_frac=0.15, min_sep_bins=3):
    """Peaks of a smoothed histogram: (centres, heights) sorted by position."""
    h, edges = np.histogram(values, bins=bins)
    hs = ndimage.gaussian_filter1d(h.astype(float), smooth)
    centres = 0.5 * (edges[:-1] + edges[1:])
    peaks = []
    thr = min_prom_frac * hs.max() if hs.max() > 0 else 0
    for i in range(1, len(hs) - 1):
        if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] > thr:
            peaks.append(i)
    kept = []
    for i in peaks:
        if kept and i - kept[-1] < min_sep_bins:
            if hs[i] > hs[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(i)
    return centres[kept], hs[kept]


def _brightness(colors):
    """(value, saturation) of 8-bit colours."""
    c = np.asarray(colors, dtype=float) / 255.0
    v = c.max(axis=1)
    s = (c.max(axis=1) - c.min(axis=1)) / np.maximum(c.max(axis=1), 1e-6)
    return v, s


def _ridge_polynomial(xs, ys, deg):
    """Polynomial through bin ridges, refitted without outlying bins."""
    coeffs = np.polyfit(xs, ys, deg)
    res = np.abs(ys - np.polyval(coeffs, xs))
    good = res < max(0.15, 2.5 * np.median(res))
    if good.sum() >= deg + 3:
        coeffs = np.polyfit(xs[good], ys[good], deg)
    return coeffs


def _to_units(coeffs_m, s, deg):
    """A polynomial y[m](x[m]) as y[u](x[u]) with x = x_u * s."""
    return np.array([coeffs_m[k] * s ** (deg - k) / s for k in range(deg + 1)])


GROUND_LEVEL_BAND_M = 0.5      #: the ground's level is looked for within this of z = 0 (rough metres)


def straighten(P, s_rough, cams_u=None, bins_m: float = 1.5, deg: int = 2):
    """Unbend a bowed reconstruction (a row is straight, its ground flat) and put the ground at ``z = 0``.

    Across the row, the bend is a polynomial through the trunk ridge (y) per bin along the row. In height, it is a
    polynomial through the heights of the camera centres ``cams_u`` (row frame, units). The robot carries the camera at
    a constant height above the ground, so its track follows the ground also where the cloud holds none (deep snow).
    The cloud goes through ``geometry.unbend`` with both polynomials, and the densest level of its ground band then
    becomes ``z = 0``. Returns the cloud and the bend: the polynomials in units, highest power first, and the levels
    ``y0`` and ``z0`` at which the row line and the ground end. The cameras go through the same bend (``argo.cameras``)."""
    z = P[:, 2] * s_rough
    y = P[:, 1] * s_rough
    x = P[:, 0] * s_rough
    zero = [0.0] * (deg + 1)
    sel_y = (z > 0.15) & (z < 0.6) & (y > 0.5) & (y < 4.5)
    xs_y, ys_y = [], []
    for lo in np.arange(x.min(), x.max(), bins_m):
        m = sel_y & (x >= lo) & (x < lo + bins_m)
        if m.sum() >= 300:
            centres, heights = _hist_peaks(y[m], bins=np.arange(0.5, 4.5, 0.04), smooth=1.5, min_prom_frac=0.3, min_sep_bins=8)
            if len(centres):
                xs_y.append(lo + 0.5 * bins_m); ys_y.append(float(centres[0]))
    out = {"y": zero, "z": zero, "y0": 0.0, "z0": 0.0}
    cams = np.zeros((0, 3)) if cams_u is None else np.asarray(cams_u, float) * s_rough
    for key, xs, ys in (("y", xs_y, ys_y), ("z", cams[:, 0], cams[:, 2])):
        if len(xs) < deg + 3:
            continue
        xs, ys = np.array(xs), np.array(ys)
        coeffs = _ridge_polynomial(xs, ys, deg)
        bow = float(np.ptp(np.polyval(coeffs, xs)))
        if bow < 0.08:
            continue
        cu = _to_units(coeffs, s_rough, deg)
        mean_u = float(np.mean(np.polyval(cu, P[:, 0])))
        cu[-1] -= mean_u                    # zero mean: the row line (the ground) ends at the level it had on average
        out[key], out[key + "0"] = cu.tolist(), mean_u if key == "y" else 0.0
        log.info("straightened the row in %s: %s bowed by %.2f m over %.0f m (%d %s)", key,
                 "trunk ridge" if key == "y" else "camera track", bow, np.ptp(xs), len(xs), "bins" if key == "y" else "cameras")
    Pu = unbend(P, out)
    band = (np.abs(Pu[:, 2]) * s_rough < GROUND_LEVEL_BAND_M) & (Pu[:, 1] * s_rough > 0.3) & (Pu[:, 1] * s_rough < 4.0)
    if band.sum() >= 300:                   # the ground at z = 0: the densest level of the unbent ground band
        centres, heights = _hist_peaks(Pu[band, 2] * s_rough, bins=np.arange(-GROUND_LEVEL_BAND_M, GROUND_LEVEL_BAND_M, 0.02), smooth=1.5, min_prom_frac=0.3, min_sep_bins=8)
        if len(centres):
            level_u = float(centres[np.argmax(heights)]) / s_rough
            cz = np.array(out["z"], float)
            cz[-1] += level_u
            out["z"] = cz.tolist()
            Pu[:, 2] -= level_u
            log.info("ground level moved by %.3f m to z = 0", -level_u * s_rough)
    return Pu, out


def row_line(P, s_rough):
    """``y`` of the trellis line from points at trunk height on the camera's near side."""
    z = P[:, 2] * s_rough
    sel = (z > 0.15) & (z < 0.6) & (P[:, 1] * s_rough > 0.5) & (P[:, 1] * s_rough < 4.5)
    y = P[sel, 1] * s_rough
    centres, heights = _hist_peaks(y, bins=np.arange(0.5, 4.5, 0.04), smooth=1.5, min_prom_frac=0.3, min_sep_bins=8)
    if len(centres) == 0:
        raise RuntimeError("no row ridge found")
    y_row = float(centres[0])
    return y_row / s_rough


def column_candidates(P, y_row_u, s, z_lo=0.25, z_hi=2.2, bin_m=0.02, band_half_width_m=BAND_HALF_WIDTH_M,
                      min_spacing_m=MIN_TREE_SPACING_M):
    """x positions where many points stack vertically inside the band."""
    z = P[:, 2] * s
    band = (np.abs(P[:, 1] - y_row_u) * s < band_half_width_m) & (z > z_lo) & (z < z_hi)
    x = P[band, 0] * s
    if len(x) < 10:
        return np.array([]), np.array([])
    centres, heights = _hist_peaks(x, bins=np.arange(x.min() - 0.1, x.max() + 0.1, bin_m), smooth=1.5,
                                   min_prom_frac=0.08, min_sep_bins=int(min_spacing_m / bin_m))
    return centres / s, heights


def column_profile(P, C, x0_u, y_row_u, s, r_max_m=0.14, z_max_m=4.5):
    """Axis, top, radius profile and brightness of the vertical column at x0 (inputs in units, outputs in m)."""
    dx = (P[:, 0] - x0_u) * s
    dy = (P[:, 1] - y_row_u) * s
    z = P[:, 2] * s
    sel = (np.abs(dx) < 0.3) & (np.abs(dy) < 0.3) & (z > 0.1) & (z < z_max_m)
    if sel.sum() < 30:
        return None
    pts = np.stack([dx[sel], dy[sel], z[sel]], 1)
    col = C[sel]
    cx, cy = np.median(pts[pts[:, 2] < 0.6, 0]) if (pts[:, 2] < 0.6).sum() > 5 else 0.0, \
        np.median(pts[pts[:, 2] < 0.6, 1]) if (pts[:, 2] < 0.6).sum() > 5 else 0.0
    bins = np.arange(0.1, z_max_m + 0.25, 0.25)
    radii, counts, centres = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pts[:, 2] >= lo) & (pts[:, 2] < hi) & (np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < r_max_m)
        if m.sum() < 5:
            radii.append(np.nan); counts.append(int(m.sum())); centres.append((cx, cy))
            continue
        ncx, ncy = np.median(pts[m, 0]), np.median(pts[m, 1])
        r = np.hypot(pts[m, 0] - ncx, pts[m, 1] - ncy)
        radii.append(float(np.percentile(r, 70)))
        counts.append(int(m.sum()))
        centres.append((float(ncx), float(ncy)))
        cx, cy = 0.7 * cx + 0.3 * ncx, 0.7 * cy + 0.3 * ncy
    radii = np.array(radii); counts = np.array(counts)
    core = np.hypot(pts[:, 0] - centres[0][0], pts[:, 1] - centres[0][1]) < r_max_m
    filled = counts >= 5
    top = float(bins[:-1][filled].max() + 0.25) if filled.any() else 0.0
    run = 0
    for f in filled:
        if not f:
            break
        run += 1
    top_contig = float(bins[run]) if run else 0.0
    if run:
        zc = pts[core, 2]
        zc = zc[zc < bins[run] + 0.25]
        if len(zc) > 5:
            top_contig = float(np.percentile(zc, 99.5))
    v, sat = _brightness(col[core]) if core.sum() else (np.array([0.0]), np.array([1.0]))
    return {"x_u": float(x0_u), "top_m": top, "top_contig_m": top_contig, "radius_m": radii.tolist(),
            "radius_med_m": float(np.nanmedian(radii[filled])) if filled.any() else np.nan,
            "radius_cv": float(np.nanstd(radii[filled]) / max(np.nanmean(radii[filled]), 1e-6)) if filled.sum() > 2 else np.nan,
            "brightness": float(np.median(v)), "saturation": float(np.median(sat)), "n_core": int(core.sum()),
            "base_xy_m": [float(centres[0][0]), float(centres[0][1])]}


def column_profiles(P, C, y_row_u, s, hyp: dict | None = None) -> list:
    """Every vertical column of the band with its measurements (height, radius, colour, branchiness), no decision."""
    h = hypotheses(hyp)
    xs, _ = column_candidates(P, y_row_u, s, z_lo=0.8, z_hi=2.0, band_half_width_m=h["band_half_width_m"], min_spacing_m=h["min_column_spacing_m"])
    profiles = []
    for x0 in xs:
        pr = column_profile(P, C, x0, y_row_u, s)
        if pr is None:
            continue
        dx = (P[:, 0] - x0) * s
        dy = (P[:, 1] - y_row_u) * s
        z = P[:, 2] * s
        r = np.hypot(dx, dy)
        ann = (r > 0.25) & (r < 0.6) & (z > 1.0) & (z < 2.0)
        core = (r < 0.12) & (z > 1.0) & (z < 2.0)
        pr["branchiness"] = float(ann.sum() / max(core.sum(), 1))    # annulus points per core point, 1-2 m up
        pr["id"] = len(profiles)
        profiles.append(pr)
    return profiles


GROUND_RING_M = (0.2, 0.8)     #: the ground around a column's foot is read from the points this far from it (min, max)


def ground_level(dx, dy, z) -> float:
    """The ground's height (m) around a column's foot: the densest centimetre of the points in the ring around it within
    0.3 m of ``z = 0`` (0 when the ring is nearly empty). ``z = 0`` is the row's ground plane, and the ground at a post
    can lie a few centimetres off it."""
    d = np.hypot(dx, dy)
    zr = z[(d > GROUND_RING_M[0]) & (d < GROUND_RING_M[1]) & (np.abs(z) < 0.3)]
    if len(zr) < 50:
        return 0.0
    h, edges = np.histogram(zr, bins=np.arange(-0.3, 0.3001, 0.01))
    k = int(np.argmax(ndimage.gaussian_filter1d(h.astype(float), 1.0)))
    return float(0.5 * (edges[k] + edges[k + 1]))


def post_top(P, x_u, y_row_u, s, base_xy_m=(0.0, 0.0), r_max_m=0.10) -> float:
    """Height of a straight post above the ground at its foot (m). The axis is fixed from the points 0.3-1.5 m up and
    is not re-centred, so a neighbouring branch cannot lead the measurement upwards. The top is where the 0.25 m bins
    stop holding points. The ground is ``ground_level`` around the foot."""
    dx = (P[:, 0] - x_u) * s - base_xy_m[0]
    dy = (P[:, 1] - y_row_u) * s - base_xy_m[1]
    z = P[:, 2] * s
    low = (np.abs(dx) < 0.25) & (np.abs(dy) < 0.25) & (z > 0.3) & (z < 1.5)
    if low.sum() < 20:
        return 0.0
    cx, cy = np.median(dx[low]), np.median(dy[low])
    core = (np.hypot(dx - cx, dy - cy) < r_max_m) & (z > 0.1)
    zc = np.sort(z[core])
    if len(zc) < 20:
        return 0.0
    bins = np.arange(0.1, zc.max() + 0.25, 0.25)
    counts, _ = np.histogram(zc, bins=bins)
    run = 0
    for c in counts:
        if c < 5:
            break
        run += 1
    top = bins[run] if run else 0.0
    zc = zc[zc < top + 0.25]
    top = float(np.percentile(zc, 99.5)) if len(zc) > 5 else float(top)
    return top - ground_level(dx - cx, dy - cy, z) if top > 0 else 0.0


def snap_column(P, x_u, y_row_u, s, window_m=0.2, hyp: dict | None = None) -> float:
    """The highest density peak of the band points within ``window_m`` of ``x_u``, in units (``x_u`` when there is none)."""
    h = hypotheses(hyp)
    z = P[:, 2] * s
    sel = (np.abs(P[:, 1] - y_row_u) * s < h["band_half_width_m"]) & (z > 0.3) & (z < 2.0) & (np.abs(P[:, 0] - x_u) * s < window_m)
    if sel.sum() < 30:
        return float(x_u)
    x = P[sel, 0] * s
    counts, edges = np.histogram(x, bins=np.arange(x.min(), x.max() + 0.02, 0.02))
    counts = ndimage.gaussian_filter1d(counts.astype(float), 1.5)
    return float(0.5 * (edges[np.argmax(counts)] + edges[np.argmax(counts) + 1]) / s)








def tree_statistics(P, C, trunks_u, posts, y_row_u, s, wires_m, hyp: dict | None = None):
    """Per-tree measurements (``treestats.describe``) on the band points nearest each trunk, without grey points,
    the posts, the wire slabs and the ground."""
    h = hypotheses(hyp)
    x = P[:, 0] * s; y = (P[:, 1] - y_row_u) * s; z = P[:, 2] * s
    tx = np.sort(np.array(trunks_u) * s)
    if len(tx) == 0:
        return []
    v, sat = _brightness(C)
    grey = (sat < h["post_max_saturation"]) & (v > 0.35)
    excl = grey.copy()
    for p in posts:
        excl |= (np.hypot(x - p["x_u"] * s - p["base_xy_m"][0], y - p["base_xy_m"][1]) < 0.12)
    for wz in wires_m:
        excl |= (np.abs(z - wz) < 0.025) & (np.abs(y) < 0.06)
    band = (np.abs(y) < TREE_HALF_WIDTH_M) & (z > -0.4) & (z < 6.0) & (~excl)
    xb, yb, zb = x[band], y[band], z[band]
    cb = C[band]
    owner = np.searchsorted(0.5 * (tx[1:] + tx[:-1]), xb)
    trees = []
    for k, x0 in enumerate(tx):
        m = owner == k
        lo = 0.5 * (tx[k - 1] + x0) if k > 0 else x0 - 0.8
        hi = 0.5 * (tx[k + 1] + x0) if k + 1 < len(tx) else x0 + 0.8
        m &= (xb > lo) & (xb < hi)
        low = m & (np.abs(zb) < 0.35)
        z_ground = 0.0                       # the local ground: the densest low height around the trunk
        if low.sum() > 50:
            h, edges = np.histogram(zb[low], bins=np.arange(-0.35, 0.36, 0.02))
            z_ground = float(0.5 * (edges[np.argmax(h)] + edges[np.argmax(h) + 1]))
        m &= (zb - z_ground) > treestats.MIN_Z_M
        if m.sum() < 100:
            continue
        d = treestats.describe(xb[m], yb[m], zb[m] - z_ground, float(x0), 0.0)
        d.update({"x_m": d["base"][0], "y_m": d["base"][1], "trunk_x_hist_m": float(x0), "z_ground_m": z_ground,
                  "mean_rgb": np.round(cb[m].mean(axis=0)).astype(int).tolist()})
        trees.append(d)
    return trees


def wire_histogram(P, trunks_u, posts, y_row_u, s, hyp: dict | None = None):
    """Height histogram of the row-line points between trees and posts: (centres, counts), the wires' evidence."""
    h = hypotheses(hyp)
    x = P[:, 0] * s; y = (P[:, 1] - y_row_u) * s; z = P[:, 2] * s
    far = np.ones(len(P), bool)
    for t in trunks_u:
        far &= np.abs(x - t * s) > 0.3
    for p in posts:
        far &= np.abs(x - p["x_u"] * s) > 0.3
    lo, hi = h["wire_z_range_m"][0], min(h["wire_z_range_m"][1], h["post_height_m"])
    sel = far & (np.abs(y) < 0.08) & (z > lo) & (z < hi)
    bins = np.arange(lo, hi, 0.02)
    counts, edges = np.histogram(z[sel], bins=bins)
    return 0.5 * (edges[:-1] + edges[1:]), counts


def detect_wires(P, trunks_u, posts, y_row_u, s, hyp: dict | None = None):
    """Heights of the trellis wires: peaks of the height histogram on the row line between trees."""
    h = hypotheses(hyp)
    centres_all, counts = wire_histogram(P, trunks_u, posts, y_row_u, s, hyp)
    if counts.sum() < 50:
        return []
    lo, hi = h["wire_z_range_m"][0], min(h["wire_z_range_m"][1], h["post_height_m"])
    z = np.repeat(centres_all, counts)
    centres, heights = _hist_peaks(z, bins=np.arange(lo, hi, 0.02), smooth=1.0, min_prom_frac=0.25, min_sep_bins=10)
    return wires_from_heights(centres, heights, h)


def wires_from_heights(centres, heights, h: dict) -> list:
    wires = []
    for c, hh in sorted(zip(centres, heights), key=lambda t: -t[1]):
        if any(abs(w["z_m"] - c) < 0.25 for w in wires):
            continue
        wires.append({"z_m": float(c), "count": float(hh)})
        if len(wires) == h["max_wires"]:
            break
    return sorted(wires, key=lambda w: w["z_m"])


def row_spacing(P, y_row_u, s, default=4.8) -> float:
    """Distance to the next row: the next ridge of trunk-height points beyond the walked row."""
    z = P[:, 2] * s
    y = (P[:, 1] - y_row_u) * s
    sel = (z > 0.15) & (z < 0.6) & (y > 2.0) & (y < 8.0)
    if sel.sum() < 200:
        return default
    centres, heights = _hist_peaks(y[sel], bins=np.arange(2.0, 8.0, 0.05), smooth=1.5, min_prom_frac=0.3, min_sep_bins=10)
    if len(centres) == 0:
        return default
    best = centres[np.argmax(heights)]
    return float(best) if 3.0 < best < 7.0 else default




def prepare(row: str, hyp: dict | None = None) -> dict:
    """The fused cloud straightened, the row line and every vertical column measured, nothing decided yet."""
    h = hypotheses(hyp)
    rd = config.row_dir(row)
    model, frame = sfm.load_model(row)
    P, C = read_ply_xyzrgb(rd / "fused" / "cloud_units.ply")
    s_rough = h["camera_height_m"] / frame["camera_height_units"]
    cams_u = model["C"] @ np.asarray(frame["R"]).T + np.asarray(frame["t"])
    P, straighten_coeffs = straighten(P, s_rough, cams_u)
    y_row_u = row_line(P, s_rough)
    log.info("%s: row line at y = %.3f units (%.2f m rough)", row, y_row_u, y_row_u * s_rough)
    profiles = column_profiles(P, C, y_row_u, s_rough, h)
    return {"row": row, "hyp": h, "frame": frame, "model": model, "P": P, "C": C, "s_rough": s_rough, "y_row_u": y_row_u,
            "straighten": straighten_coeffs, "profiles": profiles}


# ------------------------------------------------------------------ the trellis as grey segments
GREY_SAT = 0.10    #: points with a colour saturation below this are grey
SEG_MIN_Z_M = 0.15    #: grey points below this height are ground, not trellis
SEG_BAND_M = 1.5    #: grey points within this distance of the row line are searched for segments
LINK_M = 0.06    #: grey points this close are linked into one component
MIN_COMPONENT = 120    #: points a grey component needs to be searched for segments
MIN_SEGMENT = 80    #: inlier points a fitted segment needs
RANSAC_ITER = 300    #: line hypotheses tried per segment
RANSAC_TOL_M = 0.12    #: a point within this distance of the line is an inlier
MIN_POST_LENGTH_M = 1.4    #: an upright segment shorter than this is not a post
MIN_ANCHOR_LENGTH_M = 1.2    #: a leaning segment shorter than this is not an anchor
SEG_POST_RADIUS_M = (0.045, 0.12)    #: a post segment's radius lies in this range (min, max). An anchor's may reach 0.15 m
MAX_RADIUS_CV = 0.45    #: a post's radius varies along it by at most this coefficient of variation
MAX_ANCHOR_RADIUS_CV = 0.30    #: an anchor's radius varies along it by at most this coefficient of variation
MAX_BRANCHINESS = 2.0           # non-grey points in the 0.15-0.6 m annulus per grey core point
CORE_M = 0.09                   # points this close to the fitted axis measure the radius
MAX_POST_TILT_DEG = 12.0    #: a segment tilted up to this from vertical is a post
MAX_ANCHOR_TILT_DEG = 65.0    #: a segment tilted beyond the post limit and up to this is an anchor
MERGE_M = 0.3    #: segments of one kind whose bases lie this close are one
LABEL_MATCH_M = 0.6             # a segment belongs to a labelled column within this distance along the row
PIPE_BAND_M = 0.10    #: the irrigation line is searched within this distance of the row line
PIPE_Z_M = (0.2, 0.65)    #: the irrigation line is searched between these heights
PIPE_RADIUS_M = 0.01    #: the irrigation line's radius


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _extent_radius(values) -> float:
    """Half the robust (8-92 %) extent of a 1-D sample: a silhouette radius."""
    if len(values) < 3:
        return float("nan")
    return float(0.5 * (np.percentile(values, 92) - np.percentile(values, 8)))


def _point_graph(pts, link=LINK_M):
    pairs = cKDTree(pts).query_pairs(link, output_type="ndarray")
    if len(pairs) == 0:
        return coo_matrix((len(pts), len(pts))).tocsr()
    w = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    return coo_matrix((np.concatenate([w, w]), (np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]]))),
                      shape=(len(pts), len(pts))).tocsr()


def ransac_line(pts: np.ndarray, rng, tol: float = RANSAC_TOL_M, n_iter: int = RANSAC_ITER):
    """Best line through ``pts``: ``(centre, direction, inlier mask)``."""
    best = None
    n = len(pts)
    for _ in range(n_iter):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        if np.linalg.norm(d) < 0.3:
            continue
        d /= np.linalg.norm(d)
        rel = pts - pts[i]
        perp = np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)
        inl = perp < tol
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), inl)
    if best is None:
        return None
    q = pts[best[1]]
    c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    d = vt[0]
    if d[2] < 0:
        d = -d
    rel = pts - c
    perp = np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)
    return c, d, perp < tol


def segment_record(q: np.ndarray, c: np.ndarray, d: np.ndarray) -> dict:
    t = (q - c) @ d
    lo, hi = float(np.percentile(t, 1)), float(np.percentile(t, 99))
    base, top = c + lo * d, c + hi * d
    if base[2] > top[2]:
        base, top = top, base
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u1 = _unit(np.cross(d, ref)); u2 = np.cross(d, u1)
    u = u1 if abs(u1[1]) <= abs(u2[1]) else u2
    rel = q - c
    perp = np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)
    core = perp < CORE_M
    radius = _extent_radius(rel[core] @ u) if core.sum() >= 10 else _extent_radius(rel @ u)
    slices = [_extent_radius(rel[core & (t >= a) & (t < a + 0.3)] @ u) for a in np.arange(lo, hi - 0.3, 0.3)]
    slices = [r for r in slices if np.isfinite(r)]
    cv = float(np.std(slices) / max(np.mean(slices), 1e-6)) if len(slices) >= 2 else 0.0
    tilt = float(np.degrees(np.arccos(np.clip(abs(d[2]), 0, 1))))
    return {"base": base.round(3).tolist(), "top": top.round(3).tolist(), "direction": d.round(4).tolist(), "length_m": float(hi - lo),
            "radius_m": float(radius), "radius_cv": cv, "tilt_deg": tilt, "n_points": int(len(q))}


def segments_in_component(pts: np.ndarray, rng, max_lines: int = 3) -> list:
    """Straight segments of one grey cluster. RANSAC lines are fitted and their inliers removed until the remainder is small."""
    out, rest = [], pts
    for _ in range(max_lines):
        if len(rest) < MIN_SEGMENT:
            break
        fit = ransac_line(rest, rng)
        if fit is None:
            break
        c, d, inl = fit
        if inl.sum() < MIN_SEGMENT:
            break
        out.append(segment_record(rest[inl], c, d))
        rest = rest[~inl]
    return out


def branchiness(seg: dict, Pm: np.ndarray, grey: np.ndarray) -> float:
    """Non-grey points in the 0.15-0.6 m annulus around the segment, per grey point within 0.15 m of it (1-2.5 m up)."""
    a, b = np.asarray(seg["base"], float), np.asarray(seg["top"], float)
    d = b - a
    t = np.clip(((Pm - a) @ d) / max(float(d @ d), 1e-9), 0.0, 1.0)
    dist = np.linalg.norm(Pm - (a + t[:, None] * d), axis=1)
    band = (Pm[:, 2] > 1.0) & (Pm[:, 2] < 2.5)
    core = int((grey & (dist < 0.15) & band).sum())
    ann = int((~grey & (dist > 0.15) & (dist < 0.6) & band).sum())
    return float(ann / max(core, 1))


def classify_segment(seg: dict) -> str | None:
    """post (upright, post radius, bare) or anchor (leaning, long, uniform). None for wood and clutter."""
    if seg.get("branchiness", 0.0) > MAX_BRANCHINESS or not (SEG_POST_RADIUS_M[0] <= seg["radius_m"] <= 0.15):
        return None
    if seg["tilt_deg"] <= MAX_POST_TILT_DEG and seg["length_m"] >= MIN_POST_LENGTH_M and seg["radius_m"] <= SEG_POST_RADIUS_M[1] and seg.get("radius_cv", 0.0) <= MAX_RADIUS_CV:
        return "post"
    if MAX_POST_TILT_DEG < seg["tilt_deg"] <= MAX_ANCHOR_TILT_DEG and seg["length_m"] >= MIN_ANCHOR_LENGTH_M and seg.get("radius_cv", 0.0) <= MAX_ANCHOR_RADIUS_CV:
        return "anchor"
    return None


def merge_segments(segs: list) -> list:
    """Segments of one kind whose bases lie within ``MERGE_M`` are one (the longer is kept)."""
    kept = []
    for s_ in sorted(segs, key=lambda q: -q["length_m"]):
        if all(q["kind_hint"] != s_["kind_hint"] or np.hypot(s_["base"][0] - q["base"][0], s_["base"][1] - q["base"][1]) > MERGE_M for q in kept):
            kept.append(s_)
    return sorted(kept, key=lambda q: q["base"][0])


def metric_points(st: dict, s: float) -> np.ndarray:
    """The straightened cloud in metres: x along the row, y across from the row line, z up."""
    P = st["P"]
    return np.c_[P[:, 0] * s, (P[:, 1] - st["y_row_u"]) * s, P[:, 2] * s]


def detect_segments(Pm: np.ndarray, C: np.ndarray) -> list:
    """Straight grey segments of the row band that look like trellis wood, each with a ``kind_hint`` (post or anchor)
    from its geometry. The agent decides whether it is one."""
    rng = np.random.default_rng(0)
    v, sat = _brightness(C)
    grey = (sat < GREY_SAT) & (Pm[:, 2] > SEG_MIN_Z_M) & (np.abs(Pm[:, 1]) < SEG_BAND_M)
    G = Pm[grey]
    segs = []
    if len(G) >= MIN_COMPONENT:
        n_c, comp = connected_components(_point_graph(G), directed=False)
        for c in range(n_c):
            idx = np.flatnonzero(comp == c)
            if len(idx) < MIN_COMPONENT:
                continue
            q = G[idx]
            if np.ptp(q[:, 2]) < 1.0 and np.ptp(q[:, 0]) < 1.0:
                continue
            for seg in segments_in_component(q, rng):
                seg["branchiness"] = branchiness(seg, Pm, grey)
                kind = classify_segment(seg)
                if kind:
                    seg["kind_hint"] = kind
                    segs.append(seg)
    segs = merge_segments(segs)
    log.info("%d grey segments: %d post-like, %d anchor-like", len(segs), sum(q["kind_hint"] == "post" for q in segs), sum(q["kind_hint"] == "anchor" for q in segs))
    return segs


def pipe_candidate(Pm: np.ndarray, trees_x: list) -> dict | None:
    """The drip line's candidate: a dense horizontal line of points on the row line, 0.2-0.65 m up, away from the trunks."""
    xs = np.asarray(trees_x, float)
    m = (np.abs(Pm[:, 1]) < PIPE_BAND_M) & (Pm[:, 2] > PIPE_Z_M[0]) & (Pm[:, 2] < PIPE_Z_M[1])
    if xs.size:
        m &= np.min(np.abs(Pm[:, 0:1] - xs[None, :]), axis=1) > 0.3
    if m.sum() < 200:
        return None
    z = Pm[m, 2]
    h, edges = np.histogram(z, bins=np.arange(PIPE_Z_M[0], PIPE_Z_M[1] + 0.02, 0.02))
    k = int(np.argmax(h))
    zc = 0.5 * (edges[k] + edges[k + 1])
    on = m & (np.abs(Pm[:, 2] - zc) < 0.03)
    span = float(np.ptp(Pm[on, 0])) if on.sum() > 50 else 0.0
    row_len = float(np.ptp(xs)) if xs.size > 1 else 1.0
    if h[k] < 150 or span < 0.5 * row_len:
        return None
    return {"z_m": float(zc), "radius_m": PIPE_RADIUS_M, "n_points": int(on.sum()), "x_span_m": span}


# ------------------------------------------------------------------ the decisions are the agent's: these only measure
ANCHOR_ID0 = 1000      # grey segments are objects of their own (anchors are segments, not columns): ids from here


SCALE_ITERATIONS = 10          #: the post-height scale is iterated at most this often
SCALE_TOLERANCE = 1e-3         #: ... until it changes by less than this (relative)
SCALE_RANGE = (0.5, 2.0)       #: a post-height scale outside this range of the rough (camera-height) one is refused (min, max)


def scale_from_posts(st: dict, posts: list, s_prof: float, hyp: dict | None = None):
    """Metres per unit from the known post height. It is iterated to a fixed point because the measurement's windows
    are in metres. Raises ``ValueError`` when the iteration does not settle or lands far from the rough scale. The
    posts of this cloud then give no scale, because their tops are not reconstructed or the columns are no posts."""
    h = hypotheses(hyp)
    scale = s_prof
    for _ in range(SCALE_ITERATIONS):
        tops_u = []
        for p in posts:
            base = [b * scale / s_prof for b in p["base_xy_m"]]
            top = post_top(st["P"], p["x_u"], st["y_row_u"], scale, base)
            tops_u.append(top / scale if top > 0.5 else p["top_contig_m"] / s_prof)
        new = float(h["post_height_m"] / np.median(tops_u))
        settled = abs(new / scale - 1.0) < SCALE_TOLERANCE
        scale = new
        if settled:
            break
    tops = np.round(np.array(tops_u) * scale, 2).tolist()
    if not settled or not (SCALE_RANGE[0] <= scale / st["s_rough"] <= SCALE_RANGE[1]):
        raise ValueError(f"the posts give no stable scale: {scale:.3f} m/unit after {SCALE_ITERATIONS} rounds "
                         f"(rough scale {st['s_rough']:.3f}); their heights measure {tops} m at it")
    return scale, f"posts ({len(posts)}): heights {tops} m"


def rescale(st: dict, s: float, labels: dict) -> None:
    """Re-measure every column at scale ``s`` in place and keep the ids. Post tops are measured with a fixed axis."""
    for k, p in enumerate(st["profiles"]):
        pr = column_profile(st["P"], st["C"], p["x_u"], st["y_row_u"], s)
        if pr is not None:
            pr["id"], pr["branchiness"] = p["id"], p.get("branchiness", 0.0)
            st["profiles"][k] = pr
        p = st["profiles"][k]
        if labels.get(p["id"]) == "post":
            top = post_top(st["P"], p["x_u"], st["y_row_u"], s, p["base_xy_m"])
            if top > 0.5:
                p["post_top_m"] = top


def measure(st: dict, hyp: dict | None = None) -> dict:
    """The measurements before any decision: the grey segments of the band (candidates for posts and anchors, with a
    geometric hint of their kind) and the scale as given in ``inputs.toml`` or the rough one from the camera height.
    Returns the empty decisions: no labels, no wires, no pipe."""
    h = hypotheses(hyp)
    if h.get("scale_m_per_unit"):
        scale, src = float(h["scale_m_per_unit"]), "given"
    else:
        scale, src = st["s_rough"], "camera height (rough)"
    rescale(st, scale, {})
    st["segments_u"] = [dict(q, base=(np.asarray(q["base"]) / scale).tolist(), top=(np.asarray(q["top"]) / scale).tolist(), length_u=q["length_m"] / scale,
                             radius_u=q["radius_m"] / scale)
                        for q in detect_segments(metric_points(st, scale), st["C"])]
    for k, q in enumerate(st["segments_u"]):
        q["id"] = ANCHOR_ID0 + k
    log.info("%s: %d columns, %d grey segments measured; scale %.4f (%s)", st["row"], len(st["profiles"]), len(st["segments_u"]), scale, src)
    return {"labels": {}, "scale": scale, "scale_source": src, "wires": [], "wires_set": False, "pipe": None}


def segments_m(st: dict, s: float) -> list:
    return [dict(q, base=(np.asarray(q["base"]) * s).tolist(), top=(np.asarray(q["top"]) * s).tolist(), length_m=q["length_u"] * s,
                 radius_m=q["radius_u"] * s if "radius_u" in q else q["radius_m"]) for q in st.get("segments_u", [])]


def assemble(st: dict, dec: dict, hyp: dict | None = None) -> dict:
    """The layout from the decisions: posts and anchors with their segment geometry, trees with statistics, wires and
    the pipe. All are in the straightened metric frame (x along the row from the cloud's own origin)."""
    h = hypotheses(hyp)
    s, labels = dec["scale"], dec["labels"]
    P, C, y_row_u = st["P"], st["C"], st["y_row_u"]
    segs = segments_m(st, s)
    posts = []
    for p in sorted(st["profiles"], key=lambda q: q["x_u"]):
        if labels.get(p["id"]) != "post":
            continue
        x, y = p["x_u"] * s + p["base_xy_m"][0], p["base_xy_m"][1]
        near = [q for q in segs if q["kind_hint"] == "post" and abs(q["base"][0] - x) < LABEL_MATCH_M]
        top_m = float(p.get("post_top_m") or p["top_contig_m"])
        if near:
            q = max(near, key=lambda q: q["length_m"])
            rec = {k: q[k] for k in ("base", "top", "direction", "length_m", "radius_m", "radius_cv", "tilt_deg", "n_points")}
            rec["top"] = [rec["top"][0], rec["top"][1], max(rec["top"][2], top_m)] if rec["tilt_deg"] < 3 else rec["top"]
            rec["source"] = "segment"
        else:
            rec = {"base": [x, y, 0.0], "top": [x, y, top_m], "direction": [0.0, 0.0, 1.0], "length_m": top_m, "radius_m": float(p["radius_med_m"]),
                   "radius_cv": float(p["radius_cv"]), "tilt_deg": 0.0, "n_points": int(p["n_core"]), "source": "column"}
        rec.update({"id": p["id"], "x_m": float(rec["base"][0]), "y_m": float(rec["base"][1]), "top_m": float(rec["top"][2]), "brightness": p["brightness"]})
        posts.append(rec)
    anchors = [dict({k: q[k] for k in ("base", "top", "direction", "length_m", "radius_m", "radius_cv", "tilt_deg", "n_points")}, id=q["id"],
                    x_m=float(q["base"][0]), y_m=float(q["base"][1]))
               for q in segs if labels.get(q["id"]) == "anchor"]
    post_profiles = [p for p in st["profiles"] if labels.get(p["id"]) == "post"]
    trunk_cols = sorted([p for p in st["profiles"] if labels.get(p["id"]) == "tree"], key=lambda p: p["x_u"])
    trunks_u = [p["x_u"] + p["base_xy_m"][0] / s for p in trunk_cols]
    wires = [dict(w, radius_m=config.WIRE_RADIUS_M) for w in dec["wires"]]
    trees = tree_statistics(P, C, trunks_u, post_profiles, y_row_u, s, [w["z_m"] for w in wires], h)
    for t in trees:   # the column each tree came from
        k = int(np.argmin([abs(x * s - t["trunk_x_hist_m"]) for x in trunks_u]))
        t["id"] = trunk_cols[k]["id"]
    pipe = dict(dec["pipe"], radius_m=PIPE_RADIUS_M) if dec.get("pipe") else None
    return {"scale_m_per_unit": s, "scale_source": dec["scale_source"], "camera_height_m": st["frame"]["camera_height_units"] * s,
            "posts": posts, "anchors": anchors, "trees": trees, "wires": wires, "pipe": pipe,
            "row_spacing_m": row_spacing(P, y_row_u, s)}


def camera_offset_m(st: dict, s: float) -> float:
    """The cameras' median distance across the row from the row line (m, negative on the side they walk), in the unbent frame."""
    fr = st["frame"]
    C = unbend(st["model"]["C"] @ np.asarray(fr["R"]).T + np.asarray(fr["t"]), st["straighten"])
    return float(np.median(C[:, 1]) - st["y_row_u"]) * s


def write_frame(st: dict, scale: float, scale_src: str, x0_u: float) -> dict:
    """``sfm/frame.json`` with the straightening, the scale and the row origin (what moves cameras into the row frame)."""
    frame = st["frame"]
    frame["straighten_units"] = st["straighten"]["y"]
    frame["straighten_z_units"] = st["straighten"]["z"]
    frame["straighten_y0_units"] = float(st["straighten"]["y0"])
    frame["straighten_z0_units"] = float(st["straighten"]["z0"])
    frame["scale_m_per_unit"] = float(scale)
    frame["scale_source"] = scale_src
    frame["y_row_units"] = float(st["y_row_u"])
    frame["x0_units"] = float(x0_u)
    (config.row_dir(st["row"]) / "sfm" / "frame.json").write_text(json.dumps(frame, indent=2))
    return frame


def finalize(st: dict, dec: dict, hyp: dict | None = None, tree_info: dict | None = None) -> dict:
    """Write ``frame.json``, the metric ``cloud.ply`` (first tree at x = 0) and ``layout.json`` from the decisions.
    ``tree_info`` (column id -> the initial simulated tree's files and statistics) goes into the trees."""
    h = hypotheses(hyp)
    row, P, C, y_row_u = st["row"], st["P"], st["C"], st["y_row_u"]
    rd = config.row_dir(row)
    lay = assemble(st, dec, h)
    s = lay["scale_m_per_unit"]
    trees = lay["trees"]
    x0_m = trees[0]["x_m"] if trees else 0.0
    write_frame(st, s, lay["scale_source"], x0_m / s)
    write_ply(rd / "fused" / "cloud.ply", (P - np.array([x0_m / s, y_row_u, 0.0])) * s, C)

    def shift(rec):
        for k in ("base", "top"):
            if k in rec:
                rec[k] = [rec[k][0] - x0_m] + list(rec[k][1:])
        if "x_m" in rec:
            rec["x_m"] -= x0_m
        if "trunk_x_hist_m" in rec:
            rec["trunk_x_hist_m"] -= x0_m
        return rec
    for rec in trees + lay["posts"] + lay["anchors"]:
        shift(rec)
    for k, t in enumerate(trees):
        t["index"] = k
        info = (tree_info or {}).get(t["id"])
        t["traced"] = bool(info)
        if info:
            t.update({k2: v for k2, v in info.items() if k2 != "top_m"})
            t["height_m"] = float(info.get("top_m") or t["height_m"])
    columns = []
    for p in st["profiles"]:
        c = {k: v for k, v in p.items() if k != "radius_m"}
        c["x_m"] = p["x_u"] * s + p["base_xy_m"][0] - x0_m
        c["label"] = dec["labels"].get(p["id"], "other")
        columns.append(c)
    out = {"row": row, "scale_m_per_unit": s, "scale_source": lay["scale_source"], "y_row_units": float(y_row_u), "x0_units": float(x0_m / s),
           "camera_height_m": lay["camera_height_m"], "camera_offset_m": camera_offset_m(st, s), "row_spacing_m": lay["row_spacing_m"],
           "posts": lay["posts"], "anchors": lay["anchors"], "trees": trees, "wires": lay["wires"], "pipe": lay["pipe"],
           "hypotheses": h, "columns": columns,
           "frame": "row frame, metres: x along the row (first tree at 0), y across from the row line, z up; a tree's files are in its local frame (foot at the origin)"}
    (rd / "fused" / "layout.json").write_text(json.dumps(out, indent=1))
    log.info("%s: scale %.4f m/unit from %s; camera height %.2f m; next row %.2f m", row, s, lay["scale_source"], lay["camera_height_m"], lay["row_spacing_m"])
    log.info("%s: %d posts at x = %s, %d anchors, %d trees (%d traced), wires at %s, pipe %s", row, len(lay["posts"]), [round(p["x_m"], 1) for p in lay["posts"]],
             len(lay["anchors"]), len(trees), sum(t["traced"] for t in trees), [round(w["z_m"], 2) for w in lay["wires"]], f"{lay['pipe']['z_m']:.2f} m" if lay["pipe"] else "none")
    if trees:
        sp = np.diff([t["x_m"] for t in trees])
        log.info("%s: tree heights %.2f-%.2f m (median %.2f), spacing median %.2f m, branches median %d", row,
                 min(t["height_m"] for t in trees), max(t["height_m"] for t in trees), np.median([t["height_m"] for t in trees]),
                 np.median(sp) if len(sp) else 0, np.median([t["branch_count"] for t in trees]))
    return out


