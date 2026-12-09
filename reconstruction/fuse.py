"""Point cloud fusion: the depth maps of all stereo pairs fused into one row cloud.

The valid pixels of each pair are back-projected into the row frame, fused per voxel and levelled on the ground
plane. The cloud stays in SfM units until the ``reason`` stage sets the metric scale. A rough scale from the camera
height sizes the voxels and the cut-offs.

Writes ``fused/cloud_units.ply`` and ``fused/fused.json``, and the levelled row frame to ``sfm/frame.json``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from . import config, sfm
from .geometry import fit_plane_ransac, unit, voxel_downsample, write_ply
from .sky import sky_mask_photo

log = logging.getLogger("reconstruction.fuse")

ROUGH_CAMERA_HEIGHT_M = 1.4    # the camera's approximate height above the ground: the rough scale before the metric one
MAX_GROUND_TILT_DEG = 5.0      #: the dense ground plane may differ this much from the SfM's. More means the ground was not found
SKY_MIN_ELEVATION_DEG = -5.0   #: a pixel whose ray points lower than this is never sky, whatever its colour (snow is as blue)
VOXEL_M = 0.015
MAX_DEPTH_M = 9.0              # points farther from the camera are dropped
MAX_LATERAL_M = 7.0            # half width of the box kept across the row
MAX_HEIGHT_M = 4.5
MAX_DISP_GRADIENT_PX = 1.5     # pixels with a larger disparity gradient are dropped: flying pixels at depth edges


def pair_points(pair_dir: Path, T_row: np.ndarray, scale_rough: float):
    """Points (row frame, SfM units) and colours of the valid pixels of one pair's depth map."""
    meta = json.loads((pair_dir / "meta.json").read_text())
    disp = np.load(pair_dir / "disp.npy")
    valid = cv2.imread(str(pair_dir / "valid.png"), cv2.IMREAD_GRAYSCALE) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    left_bgr = cv2.imread(str(pair_dir / "left.png"))
    left = left_bgr[..., ::-1]
    K = np.array(meta["K"])
    B = float(meta["baseline_units"])
    R_wl = np.array(meta["R_wl"])
    C_l = np.array(meta["C_l"])
    d = np.where(np.isfinite(disp), disp, 0.0)
    gy, gx = np.gradient(d)
    ok = valid & np.isfinite(disp) & (disp > 0.3) & (np.hypot(gx, gy) < MAX_DISP_GRADIENT_PX)
    ok &= ~sky_pixels(left_bgr, K, R_wl, T_row)        # the stereo network gives the sky a disparity, but it is no surface
    Z = K[0, 0] * B / np.where(ok, disp, 1.0)
    ok &= (Z > 0.05) & (Z < MAX_DEPTH_M / scale_rough)
    vv, uu = np.nonzero(ok)
    z = Z[vv, uu]
    x = (uu - K[0, 2]) / K[0, 0] * z
    y = (vv - K[1, 2]) / K[1, 1] * z
    X_cam = np.stack([x, y, z], 1)
    X_sfm = X_cam @ R_wl + C_l
    X_row = X_sfm @ T_row[:3, :3].T + T_row[:3, 3]
    col = left[vv, uu]
    return X_row, col


def sky_pixels(left_bgr: np.ndarray, K: np.ndarray, R_wl: np.ndarray, T_row: np.ndarray) -> np.ndarray:
    """The sky of a rectified left image: sky-coloured pixels whose viewing ray does not point at the ground. Snow is as
    blue and bright as the sky, so a ray more than 5 degrees below the horizontal of the row frame
    (``SKY_MIN_ELEVATION_DEG``) is never sky."""
    H, W = left_bgr.shape[:2]
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones((H, W))], -1)
    up = R_wl @ T_row[2, :3]                                    # the row frame's up axis in the camera's frame (d_row = R_row R_wl^T d_cam)
    elevation = (d_cam @ up) / np.linalg.norm(d_cam, axis=-1)   # sine of the ray's elevation above the horizontal
    return sky_mask_photo(left_bgr) & (elevation > np.sin(np.radians(SKY_MIN_ELEVATION_DEG)))


def fuse(row: str, voxel_m: float = VOXEL_M, min_views: int = 2) -> dict:
    """Fuse ``<row>/stereo`` into ``<row>/fused/cloud_units.ply``. The ground plane refines the row frame."""
    rd = config.row_dir(row)
    model, frame = sfm.load_model(row)
    T_row = sfm.row_transform(dict(frame, scale_m_per_unit=None))
    scale_rough = ROUGH_CAMERA_HEIGHT_M / frame["camera_height_units"]
    voxel = voxel_m / scale_rough
    manifest = json.loads((rd / "stereo" / "manifest.json").read_text())
    pairs = [Path(m["left"]).parent for m in manifest if Path(m["disp"]).exists()]
    log.info("%s: fusing %d depth maps (rough scale %.3f m/unit, voxel %.4f units)", row, len(pairs), scale_rough, voxel)
    chunks_p, chunks_c = [], []
    n_raw = 0
    for k, pd in enumerate(pairs):
        P, Cc = pair_points(pd, T_row, scale_rough)
        keep = (np.abs(P[:, 1]) < MAX_LATERAL_M / scale_rough) & (P[:, 2] > -0.5 / scale_rough) & (P[:, 2] < MAX_HEIGHT_M / scale_rough)
        P, Cc = P[keep], Cc[keep]
        n_raw += len(P)
        Pv, Cv, _ = voxel_downsample(P, voxel, colors=Cc)
        chunks_p.append(Pv)
        chunks_c.append(Cv)
        if k % 20 == 0:
            log.info("  pair %d/%d: %d points -> %d voxels", k + 1, len(pairs), len(P), len(Pv))
    P = np.concatenate(chunks_p)
    Cc = np.concatenate(chunks_c)
    Pf, Cf, counts = voxel_downsample(P, voxel, colors=Cc, min_count=min_views)
    log.info("%s: %d raw points -> %d voxels seen by >= %d frames", row, n_raw, len(Pf), min_views)
    near = (np.abs(Pf[:, 2]) < 0.4 / scale_rough) & (np.abs(Pf[:, 1]) < 3.0 / scale_rough)
    normal, d, inl = fit_plane_ransac(Pf[near], threshold=0.03 / scale_rough, iterations=500,
                                      normal_hint=np.array([0, 0, 1.0]), max_tilt_deg=15.0)
    up = unit(normal)
    tilt = float(np.degrees(np.arccos(min(1.0, up[2]))))
    log.info("%s: ground plane normal %s, %d inliers; tilt %.2f deg", row, np.round(up, 4), inl.sum(), tilt)
    if tilt > MAX_GROUND_TILT_DEG:      # a mis-levelled row would tilt every tree and break the post-height scale
        raise RuntimeError(f"{row}: the dense ground plane is tilted {tilt:.1f} deg from the SfM's ({int(inl.sum())} inliers); "
                           "the ground was not reconstructed")
    axis = np.cross(up, [0, 0, 1.0])
    s = np.linalg.norm(axis)
    if s > 1e-9:
        axis /= s
        ang = np.arctan2(s, up[2])
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rc = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
    else:
        Rc = np.eye(3)
    Pf = Pf @ Rc.T
    Pf[:, 2] += d
    R_old, t_old = np.array(frame["R"]), np.array(frame["t"])
    frame["R"] = (Rc @ R_old).tolist()
    frame["t"] = (Rc @ t_old + np.array([0, 0, d])).tolist()
    C_row = model["C"] @ np.array(frame["R"]).T + np.array(frame["t"])
    frame["camera_height_units"] = float(np.median(C_row[:, 2]))
    (rd / "sfm" / "frame.json").write_text(json.dumps(frame, indent=2))

    out = rd / "fused"
    out.mkdir(exist_ok=True)
    write_ply(out / "cloud_units.ply", Pf, Cf)
    info = {"row": row, "pairs": len(pairs), "raw_points": int(n_raw), "voxels": int(len(Pf)),
            "voxel_units": voxel, "scale_rough_m_per_unit": scale_rough,
            "bounds_units": {"min": Pf.min(axis=0).tolist(), "max": Pf.max(axis=0).tolist()},
            "camera_height_units": frame["camera_height_units"]}
    (out / "fused.json").write_text(json.dumps(info, indent=2))
    log.info("%s: wrote %s", row, out / "cloud_units.ply")
    return info


