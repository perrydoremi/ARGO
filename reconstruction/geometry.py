"""Geometry helpers shared by the stages (numpy only)."""

from __future__ import annotations

import numpy as np


def qvec_to_rotmat(q) -> np.ndarray:
    """COLMAP quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-12)


def rotation_angle_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def fit_plane_ransac(points: np.ndarray, threshold: float, iterations: int = 400,
                     normal_hint=None, max_tilt_deg: float = 35.0, rng=None):
    """RANSAC plane fit, refined on the inliers. Returns ``(normal, d, inlier_mask)`` with ``normal . x + d = 0``. A
    ``normal_hint`` rejects planes tilted more than ``max_tilt_deg`` from it and orients the normal."""
    rng = rng or np.random.default_rng(0)
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    best = (None, None, np.zeros(n, bool))
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(iterations):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[idx]
        nrm = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(nrm)
        if norm < 1e-12:
            continue
        nrm /= norm
        if normal_hint is not None:
            c = float(np.dot(nrm, normal_hint))
            if abs(c) < cos_max:
                continue
            if c < 0:
                nrm = -nrm
        d = -float(np.dot(nrm, p0))
        dist = np.abs(pts @ nrm + d)
        inl = dist < threshold
        if inl.sum() > best[2].sum():
            best = (nrm, d, inl)
    nrm, d, inl = best
    if nrm is None:
        raise RuntimeError("plane fit failed")
    c = pts[inl].mean(axis=0)
    _, _, vt = np.linalg.svd(pts[inl] - c, full_matrices=False)
    nrm_ref = vt[2]
    if np.dot(nrm_ref, nrm) < 0:
        nrm_ref = -nrm_ref
    d_ref = -float(np.dot(nrm_ref, c))
    inl = np.abs(pts @ nrm_ref + d_ref) < threshold
    return nrm_ref, d_ref, inl


def voxel_downsample(points: np.ndarray, voxel: float, colors=None, min_count: int = 1):
    """Average points per voxel and return (points, colors or None, counts). Voxels with fewer than ``min_count`` points
    are dropped."""
    pts = np.asarray(points, dtype=np.float64)
    keys = np.floor(pts / voxel).astype(np.int64)
    kmin = keys.min(axis=0)
    keys -= kmin
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    uniq, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    out = np.zeros((len(uniq), 3))
    np.add.at(out, inv, pts)
    out /= counts[:, None]
    col = None
    if colors is not None:
        col = np.zeros((len(uniq), 3))
        np.add.at(col, inv, np.asarray(colors, dtype=np.float64))
        col /= counts[:, None]
    keep = counts >= min_count
    return out[keep], (col[keep] if col is not None else None), counts[keep]


def write_ply(path, points, colors=None):
    """Binary little-endian PLY with optional uchar RGB."""
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    has_c = colors is not None
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if has_c:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header += ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        if has_c:
            col = np.asarray(colors)
            if col.dtype != np.uint8:
                col = np.clip(col * (255.0 if col.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
            f.write(rec.tobytes())
        else:
            f.write(np.ascontiguousarray(pts).tobytes())


def read_ply_xyzrgb(path):
    """Read a binary PLY written by ``write_ply`` (float xyz + optional uchar rgb)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode().strip()
            header.append(line)
            if line == "end_header":
                break
        n = int([h for h in header if h.startswith("element vertex")][0].split()[-1])
        has_c = any("red" in h for h in header)
        if has_c:
            rec = np.frombuffer(f.read(n * 15), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            pts = np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64)
            col = np.stack([rec["r"], rec["g"], rec["b"]], 1)
            return pts, col
        pts = np.frombuffer(f.read(n * 12), dtype="<f4").reshape(n, 3).astype(np.float64)
        return pts, None


# ------------------------------------------------------------------ unbending a bowed row
NO_BEND = {"y": [0.0], "z": [0.0], "y0": 0.0, "z0": 0.0}


def unbend(P: np.ndarray, bend: dict) -> np.ndarray:
    """Unbend a bowed reconstruction as a local rotation, to first order in the bow's slope. The cloud and the cameras
    go through this one map, so what a camera sees does not change.

    In ``bend`` the row line runs along ``y = p(x) + y0`` and the ground along ``z = q(x) + z0``. The keys ``"y"`` and
    ``"z"`` hold the polynomials p and q in x, highest power first, next to ``"y0"`` and ``"z0"``. A point moves to
    ``y - p(x)`` and ``z - q(x)``, so the line becomes ``y = y0`` and the ground ``z = z0``. Along the row it moves by
    the slope times its offset from the line and from the ground, which is where a rotation by the slope puts it. A
    point on the row line at ground level keeps its x."""
    P = np.atleast_2d(np.asarray(P, float))
    cy, cz = np.asarray(bend["y"], float), np.asarray(bend["z"], float)
    x = P[:, 0]
    y1 = P[:, 1] - np.polyval(cy, x)
    z1 = P[:, 2] - np.polyval(cz, x)
    x1 = x + np.polyval(np.polyder(cy), x) * (y1 - bend["y0"]) + np.polyval(np.polyder(cz), x) * (z1 - bend["z0"])
    return np.stack([x1, y1, z1], axis=1)


def bend_back(P1: np.ndarray, bend: dict, iterations: int = 4) -> np.ndarray:
    """The inverse of ``unbend``, by fixed-point iteration on x. The slopes change slowly, so it converges in a few steps."""
    P1 = np.atleast_2d(np.asarray(P1, float))
    cy, cz = np.asarray(bend["y"], float), np.asarray(bend["z"], float)
    dy, dz = np.polyder(cy), np.polyder(cz)
    x = P1[:, 0].copy()
    for _ in range(iterations):
        x = P1[:, 0] - np.polyval(dy, x) * (P1[:, 1] - bend["y0"]) - np.polyval(dz, x) * (P1[:, 2] - bend["z0"])
    return np.stack([x, P1[:, 1] + np.polyval(cy, x), P1[:, 2] + np.polyval(cz, x)], axis=1)


def unbend_rotation(x: float, bend: dict) -> np.ndarray:
    """The rotation ``Q`` of ``unbend`` at ``x``, which is its Jacobian to first order. Directions turn as ``v' = Q v``,
    so a world-to-camera rotation becomes ``R_wc @ Q.T``. ``Q`` turns about z by minus the row line's slope and about y
    by the ground's."""
    theta = -np.arctan(np.polyval(np.polyder(np.asarray(bend["y"], float)), x))
    phi = np.arctan(np.polyval(np.polyder(np.asarray(bend["z"], float)), x))
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[np.cos(phi), 0.0, np.sin(phi)], [0.0, 1.0, 0.0], [-np.sin(phi), 0.0, np.cos(phi)]])
    return Ry @ Rz


def frame_bend(frame: dict) -> dict:
    """The bend recorded in ``sfm/frame.json`` by ``layout.write_frame``, or ``NO_BEND`` before the layout is measured."""
    if "straighten_units" not in frame:
        return dict(NO_BEND)
    if "straighten_y0_units" not in frame:
        raise KeyError("frame.json holds no row line and ground offsets of the unbending (straighten_y0_units); "
                       "rerun the reason stage")
    return {"y": frame["straighten_units"], "z": frame["straighten_z_units"],
            "y0": float(frame["straighten_y0_units"]), "z0": float(frame["straighten_z0_units"])}
