"""The loss of the tree refinement for one tree inside its envelope: the mask, depth and Chamfer terms. Its parts are
``tree_mask``, ``depth`` (in metres) and ``chamfer``.

``wood_target`` builds the target tree mask. Wood the target cannot claim (another tree's slice, no stereo depth, a
farther row, posts and wires) is ignored, never counted as background. ``refinement.optimise`` descends this loss for
every tree. Accepted trees are meshed into ``trees/variants/refined<suffix>_<k>/`` and ``trees/refine<suffix>.json``
records them.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from argo import treefile, compare, config, evaluate, layers, treefit

from refinement import coverage, envelope, raster

from reconstruction import recon

from reasoning.foreground import trellis

log = logging.getLogger("argo.refine")

VIEW_X_RANGE_M = 1.6    #: a photograph is a view of a tree when its camera is this close to the tree along the row
MAX_VIEWS = 6    #: views per tree, spread along the walk
MIN_VISIBLE = 0.15    #: a view counts when at least this share of the tree's wood falls inside the frame
WOOD_THRESH = 0.2     #: wood coverage counted as wood in a mask
LAMBDA_DEPTH = 0.125    #: weight of the depth term in the joint loss
LAMBDA_CHAMFER = 4.77    #: weight of the Chamfer term in the joint loss
CHAMFER_VOXEL_M = 0.02    #: the targeted tree's cloud is thinned to this voxel size
CHAMFER_STEP_M = 0.02    #: the simulated tree's centrelines are sampled every this far
CHAMFER_MAX_POINTS = 3000    #: at most this many cloud points per tree enter the Chamfer term
#: The skeleton geometry (envelope, tubes, Chamfer term) lives on the CPU: thousands of tiny float64 ops per loss cost
#: more to launch on the GPU than to run on a core. Only the rasteriser and the image masks are on the GPU.
GEOMETRY_DEVICE = "cpu"


# ------------------------------------------------------------------ the target tree mask
def row_depth_limit(cam: dict, layout: dict) -> float:
    """Wood deeper than this (m from the image plane) belongs to a farther row: the camera's distance to the working row's
    line plus half a row spacing."""
    y0 = next(r["y"] for r in layout["rows"] if r["index"] == 0)
    return abs(float(cam["C"][1]) - y0) + 0.5 * float(layout["row_spacing_m"])


def tree_slice(layout: dict, x: float) -> tuple[float, float]:
    """The tree's slice of the row along x: halfway to its neighbours, as the tree was traced."""
    xs = sorted(o["x"] for o in layout["objects"] if o["kind"] == "tree" and o["row"] == 0)
    i = xs.index(x)
    return (0.5 * (xs[i - 1] + xs[i]) if i > 0 else xs[i] - 0.8, 0.5 * (xs[i] + xs[i + 1]) if i + 1 < len(xs) else xs[i] + 0.8)


def stereo_pairs(cams: list) -> dict:
    """``frame file -> rectified camera`` of the frames that have their own stereo depth."""
    return {c["frame"]: c for c in cams if c["kind"] == "rectified"}


def wood_target(row: str, cam: dict, pair: dict, layout: dict, x_slice: tuple | None = None) -> tuple:
    """One photograph's masks at the working size: ``(photo, target, keep, depth)``. ``target`` is the wood coverage
    where the frame's own stereo depth is nearer than ``row_depth_limit``, above the ground and, given ``x_slice``,
    in that slice of the row. ``keep`` marks the pixels that count. ``depth`` is the depth on the target, else NaN."""
    W, H = cam["size"]
    photo = cv2.imread(str(recon.frames_dir(cam["capture"]) / cam["frame"]))
    if photo.shape[:2] != (H, W):
        photo = cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA)
    sky = compare.sky_mask_photo(photo)
    hz = compare.horizon_row(sky)
    wood = coverage.load(cam)
    wood = (~sky).astype(np.float32) if wood is None else cv2.resize(wood, (W, H), interpolation=cv2.INTER_AREA)
    wood[hz:] = ~sky[hz:]     # below the horizon: 1 on every pixel that is not sky-coloured. The depth and height tests take the ground out.
    Z = recon.stereo_depth(pair["pair_dir"], pair["baseline_m"], size=tuple(pair["size"]))
    Kp, Rp, Cp = (np.asarray(pair[k], float) for k in ("K", "R_wc", "C"))
    Kf, Rf, Cf = (np.asarray(cam[k], float) for k in ("K", "R_wc", "C"))
    v, u = np.indices(Z.shape)
    P = (np.stack([(u - Kp[0, 2]) / Kp[0, 0], (v - Kp[1, 2]) / Kp[1, 1], np.ones_like(Z)], -1) * Z[..., None]) @ Rp + Cp
    near = (Z < row_depth_limit(pair, layout)) & (P[..., 2] > evaluate.ROW_MIN_Z_M)
    if x_slice is not None:
        near &= (P[..., 0] > x_slice[0]) & (P[..., 0] < x_slice[1])
    # the rectified left camera stands where the frame's camera stands: a homography carries its pixels over
    A = Kf @ Rf @ Rp.T @ np.linalg.inv(Kp)
    near = cv2.warpPerspective(near.astype(np.uint8), A, (W, H), flags=cv2.INTER_NEAREST) > 0
    Zf = cv2.warpPerspective(((P - Cf) @ Rf.T)[..., 2].astype(np.float32), A, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    lab = layers.load(row, cam["name"])  # the image layers: posts, anchors, wires and the pipe are never tree target
    infra = np.zeros((H, W), bool)
    if lab is not None:
        infra = cv2.dilate(cv2.resize(np.isin(lab, (layers.POST, layers.WIRE)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)) > 0
    target = wood * (near & ~infra)
    keep = ~(((wood > WOOD_THRESH) & ~near) | infra)
    return photo, target, keep, np.where(target > WOOD_THRESH, Zf, np.nan)


class View:
    """One photograph of the tree: its camera and its masks as tensors."""

    def __init__(self, cam: dict, target, keep, depth, device, dtype):
        self.cam, self.name = cam, cam["name"]
        self.K, self.R, self.C = (torch.tensor(np.asarray(cam[k], float), device=device, dtype=dtype) for k in ("K", "R_wc", "C"))
        self.H, self.W = target.shape
        self.target = torch.tensor(target, device=device, dtype=dtype)
        self.keep = torch.tensor(keep, device=device, dtype=dtype)
        self.depth = torch.tensor(depth, device=device, dtype=dtype)


def visible_share(points: np.ndarray, cam: dict) -> float:
    """The share of these points that the camera sees inside its frame."""
    K, R, C = (np.asarray(cam[k], float) for k in ("K", "R_wc", "C"))
    X = (points - C) @ R.T
    z = np.maximum(X[:, 2], 1e-6)
    u, v = K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]
    return float(((X[:, 2] > 0.3) & (u >= 0) & (u < cam["size"][0]) & (v >= 0) & (v < cam["size"][1])).mean())


def select_views(tree_x: float, points: np.ndarray, cams: list) -> list:
    """Photographs with their own stereo depth, the camera within ``VIEW_X_RANGE_M`` of the tree along the row and
    at least ``MIN_VISIBLE`` of the tree's wood (``points``) in the frame, spread along the walk."""
    pairs = stereo_pairs(cams)
    near = [c for c in cams if c["kind"] == "frame" and c["frame"] in pairs and abs(c["C"][0] - tree_x) < VIEW_X_RANGE_M
            and visible_share(points, c) >= MIN_VISIBLE]
    near.sort(key=lambda c: c["C"][0])
    if len(near) <= MAX_VIEWS:
        return near
    return [near[i] for i in np.linspace(0, len(near) - 1, MAX_VIEWS).round().astype(int)]


def mask_areas(sim: torch.Tensor, target: torch.Tensor, keep: torch.Tensor) -> tuple:
    """Intersection and union of the simulated and the target tree masks over the pixels that count (the target is 0 on the others)."""
    return (sim * target).sum(), ((sim + target - sim * target) * keep).sum()


# ------------------------------------------------------------------ geometry
def place(points: list, yaw_deg: float, x: float, y: float):
    """Tree-frame points -> scene frame (torch), the placement being fixed (the envelope carries the yaw correction)."""
    a = np.radians(yaw_deg)
    R = torch.tensor([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]], device=points[0].device, dtype=points[0].dtype)
    t = torch.tensor([x, y, 0.0], device=points[0].device, dtype=points[0].dtype)
    return [p @ R.T + t for p in points]


def free_organs(entry: dict) -> set:
    """The organs bridged between the skeletonization's tree and the completed one: they may move over the full bounds."""
    src = entry.get("source_tree")
    if not src or not Path(src).exists():
        return set()
    return set(treefile.bridged(treefile.Tree.load(src), treefile.Tree.load(entry["tree"])))


# ------------------------------------------------------------------ the targeted tree's points
def row_cloud(row: str, layout: dict) -> np.ndarray:
    """The fit capture's cloud in the scene frame, restricted to the row band, without the infrastructure and
    voxel-downsampled."""
    P, _ = recon.cloud(config.fit_capture(row))
    info = recon.layout(config.fit_capture(row))
    band = (np.abs(P[:, 1]) < evaluate.ROW_BAND_M) & (P[:, 2] > evaluate.ROW_MIN_Z_M) & ~trellis.exclusion_mask(P, info)
    P = P[band] + np.asarray(layout["shift"], float)
    v = np.floor(P / CHAMFER_VOXEL_M).astype(np.int64)
    v -= v.min(axis=0)
    key = (v[:, 0] * 1_000_003 + v[:, 1]) * 1_000_003 + v[:, 2]
    _, idx = np.unique(key, return_index=True)
    return P[np.sort(idx)]


def chamfer_term(cloud: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """HyperCD's one-sided term: the mean over the targeted tree's points of arcosh(1 + squared distance to the nearest tree sample)."""
    x = (1 + torch.cdist(cloud, p).min(dim=1).values ** 2).clamp(min=1 + 1e-5)
    return torch.log(x + torch.sqrt(1 + x) * torch.sqrt(x - 1)).mean()


# ------------------------------------------------------------------ one tree
class TreeRefiner:
    """One tree: its views, its cloud points, its envelope and its tubes. Nothing of another tree enters its loss. ``device``
    is the rasteriser's, where the views' masks live. The geometry is on ``GEOMETRY_DEVICE``."""

    def __init__(self, row: str, k: int, layout: dict, fit: dict, cams: list, device="cuda", dtype=torch.float64, cloud: np.ndarray | None = None):
        self.device, self.dtype = device, dtype
        self.lambda_depth = LAMBDA_DEPTH          #: the depth term's weight (0 for the ablation without it)
        self.tree = next(t for t in fit["trees"] if t["index"] == k)
        self.obj = next(o for o in layout["objects"] if o["kind"] == "tree" and o.get("tree_index") == k)
        self.set_tree(treefile.Tree.load(self.tree["tree"]), free_organs(self.tree), bool(self.tree.get("twin")))
        x_slice = tree_slice(layout, self.obj["x"])
        pairs = stereo_pairs(cams)
        pts, rads = self.env.apply(self.env.identity())
        wood = envelope.surface_samples(self.placed(pts), rads, CHAMFER_STEP_M)[0].cpu().numpy()
        self.views = []
        for c in select_views(self.obj["x"], wood, cams):
            _, target, keep, depth = wood_target(row, c, pairs[c["frame"]], layout, x_slice)
            self.views.append(View(c, target, keep, depth, device, dtype))
        self.stack_views()
        # the targeted tree's points: the cloud in its slice of the row
        self.cloud = None
        if cloud is not None and len(cloud):
            sel = cloud[(cloud[:, 0] > x_slice[0]) & (cloud[:, 0] < x_slice[1])]
            if len(sel) > CHAMFER_MAX_POINTS:
                sel = sel[np.random.default_rng(k).choice(len(sel), CHAMFER_MAX_POINTS, replace=False)]
            if len(sel) >= 50:
                self.cloud = torch.tensor(sel, device=GEOMETRY_DEVICE, dtype=dtype)

    def stack_views(self) -> None:
        """The views' masks as batches [n, H, W] for ``image_terms`` (every view is at the working size)."""
        if self.views:
            self.targets = torch.stack([v.target for v in self.views])
            self.keeps = torch.stack([v.keep for v in self.views])
            self.depths = torch.stack([v.depth for v in self.views])

    def set_tree(self, tree: treefile.Tree, free: set, traced: bool) -> None:
        """The tree to parametrise (its envelope, the organs left free, whether it was traced)."""
        self.orig = tree
        self.env = envelope.Envelope(tree, traced=traced, free=free, device=GEOMETRY_DEVICE, dtype=self.dtype)
        pts, rads = self.env.apply(self.env.identity())
        self.tubes = raster.Tubes(self.placed(pts), rads, self.env.level)

    def placed(self, pts: list) -> list:
        return place(pts, self.obj["yaw"], self.obj["x"], self.obj["y"])

    def image_terms(self, V: torch.Tensor, faces: torch.Tensor) -> tuple:
        """Tree mask loss and depth loss (NICE-SLAM's mapping form), both pooled over the views (rendered in one batch)."""
        if not self.views:
            return 0.0, 0.0
        sim, depth, weight = raster.render_views(V, faces, self.views)          # [n, H, W] each
        inter, union = mask_areas(sim, self.targets, self.keeps)
        sel = (weight > 0.05) & torch.isfinite(self.depths)
        dep = torch.abs(depth[sel] - self.depths[sel]).sum()  # select first: NaNs outside ``sel`` must not reach the graph
        return 1 - inter / (union + 1e-6), dep / max(int(sel.sum()), 1)

    def loss(self, u: torch.Tensor, use_chamfer: bool = True):
        """Total loss and its parts. ``use_chamfer=False`` drops the Chamfer term."""
        theta = self.env.theta(u)
        pts, rads = self.env.apply(theta)
        placed = self.placed(pts)
        mask, dep = self.image_terms(self.tubes.vertices(placed, rads), self.tubes.faces)
        cham = 0.0
        if use_chamfer and self.cloud is not None:
            cham = chamfer_term(self.cloud, envelope.surface_samples(placed, rads, CHAMFER_STEP_M)[0])
        total = mask + getattr(self, "lambda_depth", LAMBDA_DEPTH) * dep + LAMBDA_CHAMFER * cham + 0.0 * theta.sum()     # a tensor even when nothing measures the tree (no gradient, no move)
        parts = [float(x) if not torch.is_tensor(x) else x.detach() for x in (mask, dep, cham)]
        values = torch.stack([torch.as_tensor(x, dtype=self.dtype, device=self.device) for x in parts]).tolist()   # one wait for the GPU
        return total, dict(zip(("tree_mask", "depth", "chamfer"), values))


# ------------------------------------------------------------------ row
def variant_prefix(suffix: str = "") -> str:
    """Refined variants are ``refined<suffix>_<k>``. ``suffix`` names an ablation (e.g. ``_img``)."""
    return f"refined{suffix}"


def mesh_variant(row: str, k: int, tree: treefile.Tree, articulated: bool = False, suffix: str = "") -> Path:
    """Write the refined tree (``trees/refined<suffix>/tree_<k>.json``) and mesh it into the variant. A physics asset
    built for the earlier geometry is removed unless it is rebuilt here (``ensure_articulated`` rebuilds it on demand)."""
    out = treefit.variants_root(row) / f"{variant_prefix(suffix)}_{k:02d}"
    out.mkdir(parents=True, exist_ok=True)
    if not articulated:
        (out / "tree_articulated.usd").unlink(missing_ok=True)
    tree_path = config.row_dir(row) / "trees" / variant_prefix(suffix) / f"tree_{k:02d}.json"
    tree_path.parent.mkdir(parents=True, exist_ok=True)
    tree.save(tree_path)
    from ltreesim.tools.tree_mesh import mesh_tree
    mesh_tree(tree_path, out, articulated=articulated)
    return out


def record_path(row: str, suffix: str = "") -> Path:
    return config.row_dir(row) / "trees" / f"refine{suffix}.json"


def ensure_articulated(row: str, suffix: str = "") -> int:
    """Build the physics asset of every accepted refined tree that lacks one (cached)."""
    out_path = record_path(row, suffix)
    if not out_path.exists():
        return 0
    n = 0
    for rec in json.loads(out_path.read_text())["trees"]:
        if not rec.get("accepted"):
            continue
        k = rec["index"]
        out = treefit.variants_root(row) / f"{variant_prefix(suffix)}_{k:02d}"
        tree_path = config.row_dir(row) / "trees" / variant_prefix(suffix) / f"tree_{k:02d}.json"
        if not (out / "tree_articulated.usd").exists() and tree_path.exists():
            mesh_variant(row, k, treefile.Tree.load(tree_path), articulated=True, suffix=suffix)
        n += (out / "tree_articulated.usd").exists()
    log.info("%s: %d refined variants carry a physics asset", row, n)
    return n


