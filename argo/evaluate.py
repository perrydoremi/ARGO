"""The fused cloud projected into the cameras.

``project_cloud`` writes the depth and mask of the whole cloud and of the working row's own band (``row_projection``)
under ``recon/depth_pc_fs/``. The background errors are taken outside the band's mask.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from argo import cameras, config

log = logging.getLogger("argo.evaluate")

# half-width of the band around the row line whose points count as the row's own wood
ROW_BAND_M = 1.2
ROW_MIN_Z_M = 0.12    #: cloud points below this height are ground, not the row
VOXEL_M = 0.015    #: the fused cloud is splatted into a camera with this voxel size
SPLAT_MAX_DEPTH_M = 12.0    #: the cloud's splats reach this far


# ------------------------------------------------------------------ the fused cloud projected into the cameras
def splat_depth(points, cam: dict, voxel: float = VOXEL_M, max_depth: float = SPLAT_MAX_DEPTH_M):
    """Z-buffered square splats of ``points`` seen by ``cam``: depth (NaN where nothing) and the hit mask. ``points`` is an
    array, or a torch tensor already on the GPU (``project_cloud`` uploads the cloud once for all its cameras)."""
    import torch
    if isinstance(points, torch.Tensor) or (torch.cuda.is_available() and len(points) > 100_000):
        return _splat_torch(points if isinstance(points, torch.Tensor) else torch.as_tensor(np.asarray(points, np.float64), device="cuda"), cam, voxel, max_depth)
    W, H = cam["size"]
    u, v, z = cameras.project(points, cam)
    ok = np.isfinite(z) & (z > 0.2) & (z < max_depth) & (u > -4) & (u < W + 4) & (v > -4) & (v < H + 4)
    u, v, z = u[ok], v[ok], z[ok]
    depth = np.full((H, W), np.inf, np.float32)
    if len(z) == 0:
        depth[:] = np.nan
        return depth, np.zeros((H, W), bool)
    f = float(np.asarray(cam["K"])[0, 0])
    # half-size of the splat in pixels: a voxel at depth z covers f*voxel/z pixels
    r_px = np.clip(np.round(0.5 * f * voxel / z - 0.5), 0, 3).astype(int)
    order = np.argsort(-z)  # far first, so the nearest assignment lands last
    u, v, z, r_px = u[order], v[order], z[order], r_px[order]
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    for r in range(int(r_px.max()) + 1):
        sel = r_px >= r
        if not sel.any():
            break
        for dx, dy in _ring(r):
            x = ui[sel] + dx
            y = vi[sel] + dy
            inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            zz = z[sel][inside]
            # the nearer point wins a pixel
            flat = y[inside] * W + x[inside]
            current = depth.reshape(-1)[flat]
            closer = zz < current
            depth.reshape(-1)[flat[closer]] = zz[closer]
    mask = np.isfinite(depth)
    depth[~mask] = np.nan
    return depth, mask


def _ring(r: int) -> list:
    """The pixel offsets at Chebyshev distance ``r``."""
    return [(0, 0)] if r == 0 else [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if max(abs(dx), abs(dy)) == r]


def _splat_torch(P, cam: dict, voxel: float, max_depth: float):
    """``splat_depth`` on the GPU. The splats are the same and a scatter-min keeps the nearest depth per pixel."""
    import torch
    dev = P.device
    W, H = cam["size"]
    R = torch.as_tensor(np.asarray(cam["R_wc"], float), device=dev)
    C = torch.as_tensor(np.asarray(cam["C"], float), device=dev)
    K = np.asarray(cam["K"], float)
    X = (P.double() - C) @ R.T
    z = X[:, 2]
    u = K[0, 0] * X[:, 0] / z + K[0, 2]
    v = K[1, 1] * X[:, 1] / z + K[1, 2]
    ok = torch.isfinite(z) & (z > 0.2) & (z < max_depth) & (u > -4) & (u < W + 4) & (v > -4) & (v < H + 4)
    u, v, z = u[ok], v[ok], z[ok].float()
    depth = torch.full((H * W,), float("inf"), device=dev)
    if len(z):
        r_px = torch.clamp(torch.round(0.5 * K[0, 0] * voxel / z - 0.5), 0, 3).long()
        ui, vi = torch.round(u).long(), torch.round(v).long()
        for r in range(int(r_px.max()) + 1):
            sel = r_px >= r
            for dx, dy in _ring(r):
                x, y = ui[sel] + dx, vi[sel] + dy
                inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                depth.scatter_reduce_(0, (y[inside] * W + x[inside]), z[sel][inside], reduce="amin")
    depth = depth.view(H, W).cpu().numpy()
    mask = np.isfinite(depth)
    depth[~mask] = np.nan
    return depth, mask


def project_cloud(capture: str, P: np.ndarray, cams: list, force: bool = False) -> Path:
    """Project the metric cloud (row frame) into every camera of ``cams`` except the overviews. The full cloud and the
    own-row band are each written as depth and mask under ``recon/depth_pc_fs/``."""
    row_band = (np.abs(P[:, 1]) < ROW_BAND_M) & (P[:, 2] > ROW_MIN_Z_M)
    out = config.recon_dir(capture) / "depth_pc_fs"
    out.mkdir(exist_ok=True)
    todo = [cam for cam in cams if cam["kind"] != "overview" and (force or not (out / f"{cam['name']}_depth.npy").exists())]
    full, band = P, P[row_band]
    import torch
    if todo and torch.cuda.is_available():          # the cloud goes to the GPU once for every camera
        full, band = (torch.as_tensor(np.asarray(a, np.float64), device="cuda") for a in (full, band))
    n = 0
    for cam in todo:
        depth, mask = splat_depth(full, cam)
        np.save(out / f"{cam['name']}_depth.npy", depth.astype(np.float16))
        cv2.imwrite(str(out / f"{cam['name']}_mask.png"), (mask * 255).astype(np.uint8))
        depth_r, mask_r = splat_depth(band, cam)
        np.save(out / f"{cam['name']}_rowdepth.npy", depth_r.astype(np.float16))
        cv2.imwrite(str(out / f"{cam['name']}_rowmask.png"), (mask_r * 255).astype(np.uint8))
        n += 1
    log.info("%s: the fused cloud projected into %d cameras under %s", capture, n, out)
    return out


def row_projection(cam: dict):
    """(depth, mask) of the own-row band projected into this camera, or (None, None)."""
    d = config.recon_dir(cam["capture"]) / "depth_pc_fs" / f"{cam['name']}_rowdepth.npy"
    if not d.exists():
        return None, None
    depth = np.load(d).astype(np.float32)
    mask = cv2.imread(str(d.with_name(f"{cam['name']}_rowmask.png")), cv2.IMREAD_GRAYSCALE) > 0
    return depth, mask
