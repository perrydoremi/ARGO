"""A tree's tubes as triangles and their differentiable mask and depth (nvdiffrast), for the tree refinement. The sweep
is that of the meshes Isaac renders (``ltreesim.generator.branch_tube``), with rings by branch level and segments by
base radius. The topology is fixed, so the vertices stay differentiable in the centrelines and radii.
"""

from __future__ import annotations

import numpy as np
import nvdiffrast.torch as dr
import torch

RING_SPACING_M = (0.06, 0.08, 0.10)
RING_SEGMENTS = ((0.02, 16), (0.01, 12), (0.005, 8), (0.0, 6))
MIN_RADIUS_M = 5e-4
SUPERSAMPLE = 2      #: rasterised at this many times the view's size: coverage of wood thinner than a pixel
NEAR_M, FAR_M = 0.3, 200.0

_context = None


def _segments(radius: float) -> int:
    return next(n for floor, n in RING_SEGMENTS if radius >= floor)


def _normals(centres: np.ndarray) -> np.ndarray:
    """Rotation-minimising normals along a polyline."""
    t = np.gradient(centres, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    seed = np.array([0.0, 0.0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n = np.cross(t[0], seed)
    out = np.empty_like(t)
    for i, ti in enumerate(t):
        n = n - float(n @ ti) * ti
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            n = np.cross(ti, seed if abs(ti @ seed) < 0.9 else np.array([0.0, 1.0, 0.0]))
            norm = np.linalg.norm(n)
        n = n / norm
        out[i] = n
    return out


class Tubes:
    """Capped tubes around polylines. ``vertices`` follows later positions of the same polylines."""

    def __init__(self, points: list, radii: list, levels: list | None = None):
        device, dtype = points[0].device, points[0].dtype
        self.items, faces, offset = [], [], 0
        for i, (p, r) in enumerate(zip(points, radii)):
            P = p.detach().cpu().numpy()
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) if len(P) > 1 else np.zeros(1)
            if len(P) < 2 or s[-1] < 1e-9:
                self.items.append(None)
                continue
            level = levels[i] if levels is not None else 0
            spacing = RING_SPACING_M[min(level, len(RING_SPACING_M) - 1)]
            n = int(np.clip(round(s[-1] / spacing) + 1, 3, max(len(P), 3)))
            m = _segments(float(r[0]))
            f = np.linspace(0.0, 1.0, n)
            centres = np.stack([np.interp(f * s[-1], s, P[:, k]) for k in range(3)], axis=1)
            theta = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
            self.items.append({"f": torch.tensor(f, device=device, dtype=dtype), "n0": torch.tensor(_normals(centres), device=device, dtype=dtype),
                               "cos": torch.tensor(np.cos(theta), device=device, dtype=dtype), "sin": torch.tensor(np.sin(theta), device=device, dtype=dtype)})
            a = np.arange(n - 1)[:, None] * m + np.arange(m)[None, :]
            a2 = np.arange(n - 1)[:, None] * m + (np.arange(m)[None, :] + 1) % m
            faces += [np.stack([a, a2, a + m], -1).reshape(-1, 3), np.stack([a2, a2 + m, a + m], -1).reshape(-1, 3)]
            base, tip, last = n * m, n * m + 1, (n - 1) * m + np.arange(m)
            k, k2 = np.arange(m), (np.arange(m) + 1) % m
            faces += [np.stack([np.full(m, base), k2, k], -1), np.stack([np.full(m, tip), last, (n - 1) * m + k2], -1)]
            for j in range(len(faces) - 4, len(faces)):
                faces[j] = faces[j] + offset
            offset += n * m + 2
        self.faces = torch.tensor(np.concatenate(faces), device=device, dtype=torch.int32)

    def vertices(self, points: list, radii: list) -> torch.Tensor:
        out = []
        for p, r, it in zip(points, radii, self.items):
            if it is None:
                continue
            seg = torch.linalg.norm(p[1:] - p[:-1], dim=1)
            s = torch.cat([torch.zeros(1, dtype=p.dtype, device=p.device), torch.cumsum(seg, 0)])
            t = it["f"] * s[-1]
            idx = torch.searchsorted(s.detach(), t.detach(), right=True).clamp(1, len(s) - 1)
            w = ((t - s[idx - 1]) / (s[idx] - s[idx - 1] + 1e-12)).clamp(0, 1)
            c = p[idx - 1] * (1 - w)[:, None] + p[idx] * w[:, None]
            rr = (r[idx - 1] * (1 - w) + r[idx] * w).clamp(min=MIN_RADIUS_M)
            d = c.detach()
            tan = torch.cat([d[1:2] - d[:1], 0.5 * (d[2:] - d[:-2]), d[-1:] - d[-2:-1]])
            tan = tan / tan.norm(dim=1, keepdim=True).clamp(min=1e-12)
            n = it["n0"] - (it["n0"] * tan).sum(1, keepdim=True) * tan
            n = n / n.norm(dim=1, keepdim=True).clamp(min=1e-12)
            b = torch.cross(tan, n, dim=1)
            ring = c[:, None, :] + rr[:, None, None] * (it["cos"][None, :, None] * n[:, None, :] + it["sin"][None, :, None] * b[:, None, :])
            out += [ring.reshape(-1, 3), c[[0, -1]]]
        return torch.cat(out)


def context(device) -> dr.RasterizeCudaContext:
    global _context
    if _context is None:
        _context = dr.RasterizeCudaContext(device=device)
    return _context


def render(vertices: torch.Tensor, faces: torch.Tensor, view) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(occupancy[H, W], depth[H, W], weight[H, W])`` of the triangles in the view: coverage with analytic edge gradients and
    the mean depth of the covered samples. The outputs are on the view's device (the GPU). The vertices may come from the CPU."""
    occ, depth, m = render_views(vertices, faces, [view])
    return occ[0], depth[0], m[0]


def render_views(vertices: torch.Tensor, faces: torch.Tensor, views: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``render`` of the same triangles in several views of one size at once (nvdiffrast's instanced mode):
    ``(occupancy[n, H, W], depth[n, H, W], weight[n, H, W])``."""
    dev = views[0].C.device
    vertices, faces = vertices.to(dev), faces.to(dev)
    W, H = views[0].W, views[0].H
    K = torch.stack([v.K for v in views])                              # [n, 3, 3]
    R = torch.stack([v.R for v in views])
    C = torch.stack([v.C for v in views])
    X = (vertices[None] - C[:, None]) @ R.transpose(1, 2)              # [n, V, 3]
    z = X[..., 2]
    cx = 2.0 * (K[:, 0, 0, None] * X[..., 0] + K[:, 0, 2, None] * z) / W - z
    cy = 2.0 * (K[:, 1, 1, None] * X[..., 1] + K[:, 1, 2, None] * z) / H - z    # nvdiffrast's row 0 is y = -1: image rows as they are
    cz = (FAR_M + NEAR_M) / (FAR_M - NEAR_M) * z - 2.0 * FAR_M * NEAR_M / (FAR_M - NEAR_M)
    pos = torch.stack([cx, cy, cz, z], -1).float()                       # [n, V, 4]
    glctx = context(dev)
    rast, _ = dr.rasterize(glctx, pos, faces, resolution=[H * SUPERSAMPLE, W * SUPERSAMPLE])
    mask = (rast[..., 3:] > 0).float()
    cover = dr.antialias(mask, rast, pos, faces)
    zv, _ = dr.interpolate(z[..., None].float(), rast, faces)
    pool = lambda a: torch.nn.functional.avg_pool2d(a[..., 0][:, None], SUPERSAMPLE)[:, 0]
    occ = pool(cover)
    m = pool(mask)
    depth = pool(zv * mask) / m.clamp(min=1e-6)
    return occ.to(vertices.dtype), depth.to(vertices.dtype), m.to(vertices.dtype)
