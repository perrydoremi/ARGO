"""The statistics of one tree from the points of its cloud: trunk base and lean, height, occupancy profiles, canopy
radius, primary-branch count."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

PROFILE_BINS = 20
RADIAL_BINS = 12
RADIAL_MAX = 0.6          # of the height
AZ_BINS = 24
SHELL_RADIUS_M = (0.12, 0.22)
SHELL_Z_MIN_M = 0.25
MIN_Z_M = 0.12            # points below this height are left out: the ground and the trunk's foot
def trunk_axis(px, py, pz, x0, y0=0.0):
    """Base (x, y) on the ground, unit axis direction and lean of the trunk."""
    wide = (pz > MIN_Z_M) & (pz < 0.6) & (np.abs(px - x0) < 0.08) & (np.abs(py - y0) < 0.7)
    if wide.sum() > 10:
        y0 = float(np.median(py[wide]))
    foot = (pz < 0.45) & (np.abs(px - x0) < 0.12) & (np.abs(py - y0) < 0.15)
    base = (float(np.median(px[foot])), float(np.median(py[foot]))) if foot.sum() > 10 else (float(x0), float(y0))
    core = (pz > 0.1) & (pz < 1.5) & (np.hypot(px - base[0], py - base[1]) < 0.1)
    if core.sum() > 20:
        A = np.stack([pz[core], np.ones(core.sum())], 1)
        ax_, bx = np.linalg.lstsq(A, px[core], rcond=None)[0]
        ay_, by = np.linalg.lstsq(A, py[core], rcond=None)[0]
        axis_dir = np.array([ax_, ay_, 1.0])
        axis_dir /= np.linalg.norm(axis_dir)
        base = (float(bx), float(by))
    else:
        axis_dir = np.array([0.0, 0.0, 1.0])
    lean_deg = float(np.degrees(np.arctan2(np.hypot(axis_dir[0], axis_dir[1]), axis_dir[2])))
    return base, axis_dir, lean_deg


def shell_branch_count(pz, r, az, height) -> int:
    """Number of connected point clusters on the shell ``SHELL_RADIUS_M`` around the axis."""
    shell = (r > SHELL_RADIUS_M[0]) & (r < SHELL_RADIUS_M[1]) & (pz > SHELL_Z_MIN_M) & (pz < height - 0.05)
    if shell.sum() < 3:
        return 0
    zi = ((pz[shell] - SHELL_Z_MIN_M) / 0.06).astype(int)
    ai = (az[shell] / 15.0).astype(int) % 24
    grid = np.zeros((zi.max() + 1, 24), int)
    np.add.at(grid, (zi, ai), 1)
    occ = grid >= 1
    lab, n = ndimage.label(np.concatenate([occ, occ], axis=1), structure=np.ones((3, 3)))
    counted = set()
    for comp in range(1, n + 1):
        cells = np.argwhere(lab == comp)
        if len(cells) < 3 or cells[:, 1].min() >= 24:
            continue
        counted.add((int(cells[:, 0].min()), int(cells[:, 0].max()), int(cells[:, 1].min() % 24)))
    return len(counted)


def describe(px, py, pz, x0, y0=0.0, weights=None) -> dict:
    """The tree's statistics from its points (metres, row frame)."""
    px, py, pz = (np.asarray(a, float) for a in (px, py, pz))
    w = np.ones(len(px)) if weights is None else np.asarray(weights, float)
    base, axis_dir, lean = trunk_axis(px, py, pz, x0, y0)
    height = float(np.percentile(pz, 99.5))
    rel = np.stack([px - base[0], py - base[1], pz], 1)
    along = rel @ axis_dir
    r = np.linalg.norm(rel - np.outer(along, axis_dir), axis=1)
    az = np.degrees(np.arctan2(py - base[1], px - base[0])) % 360
    zn = np.clip(pz / max(height, 1e-6), 0, 0.9999)
    vert = np.histogram(zn, bins=PROFILE_BINS, range=(0, 1), weights=w)[0]
    rad = np.histogram(np.clip(r / max(height, 1e-6), 0, RADIAL_MAX - 1e-4), bins=RADIAL_BINS, range=(0, RADIAL_MAX), weights=w)[0]
    far = r > 0.15
    azh = np.histogram(az[far], bins=AZ_BINS, range=(0, 360), weights=w[far])[0]
    return {
        "base": [base[0], base[1]], "lean_deg": lean, "height_m": height,
        "canopy_radius_m": float(np.percentile(r, 90)), "canopy_ratio": float(np.percentile(r, 90) / max(height, 1e-6)),
        "width_across_m": float(np.percentile(np.abs(py - base[1]), 95) * 2),
        "width_along_m": float(np.percentile(px, 97) - np.percentile(px, 3)),
        "branch_count": int(shell_branch_count(pz, r, az, height)),
        "profile_vertical": (vert / max(vert.sum(), 1e-9)).tolist(),
        "profile_radial": (rad / max(rad.sum(), 1e-9)).tolist(),
        "profile_azimuth": (azh / max(azh.sum(), 1e-9)).tolist(),
        "n_points": int(len(px)),
    }
