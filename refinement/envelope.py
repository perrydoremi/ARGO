"""The envelope: the pose and shape parameters of a tree, and the gates a refined tree must pass against its
original.

The parameterisation is bounded (``BOUNDS``) and hierarchical: children follow their parent. The whole-tree height
scale is off (a bound of 0 in ``BOUNDS``), because the tree is metric from the stereo depth.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from argo.treefile import Tree, fraction_at, woody_lists

#: Hard bounds, symmetric about the identity (0 for angles / offsets / logs / droop). A bound of 0 switches the parameter
#: off: it stays at the identity and has no gradient.
BOUNDS = {
    "yaw_deg": 20.0, "log_height": 0.0, "base_xy_m": 0.05, "lean_deg": 2.0,
    "azimuth_deg": 25.0, "elevation_deg": 15.0, "log_length": math.log(1.25), "droop": 0.15,
}
GLOBAL_NAMES = ("yaw_deg", "log_height", "base_x_m", "base_y_m", "lean_x_deg", "lean_y_deg")    #: a tree's global parameters
BRANCH_NAMES = ("azimuth_deg", "elevation_deg", "log_length", "droop")    #: each branch's parameters
GLOBAL_BOUNDS = (BOUNDS["yaw_deg"], BOUNDS["log_height"], BOUNDS["base_xy_m"], BOUNDS["base_xy_m"], BOUNDS["lean_deg"], BOUNDS["lean_deg"])
BRANCH_BOUNDS = (BOUNDS["azimuth_deg"], BOUNDS["elevation_deg"], BOUNDS["log_length"], BOUNDS["droop"])
# A traced branch keeps this fraction of the bounds. Bridged fragments get the full range.
TRACED_BOUND_SCALE = 0.25

#: Gates: what a refined tree may differ from its original in, and absolute sanity limits. The two physics checks
#: (``ltreesim.tree_physics.feasibility``) look for joints whose sag-free rest angle exceeds the rupture angle of their
#: section, and for joints whose spring is weaker than the gravitational stiffness of the subtree they carry. They are
#: always reported in the metrics and fail the gate only when their limit here is a number (None = report only).
GATES = {
    "base_xy_m": 0.075, "base_z_m": 0.02, "trunk_tilt_deg": 10.0, "trunk_tilt_change_deg": 3.0, "min_branch_z_m": 0.03,
    "min_branch_z_drop_m": 0.005,
    "attach_gap_m": 0.005, "length_ratio": (0.7, 1.4), "turn_angle_deg": 35.0, "turn_angle_increase_deg": 12.0,
    "top_ratio": (0.85, 1.15), "volume_ratio": (0.6, 1.6),
    "physics_over_rupture_joints": None, "physics_unstable_joints": None,
}


def _unit(v, eps=1e-9):
    return v / (torch.linalg.norm(v) + eps)


def rodrigues(axis, angle_rad):
    """Rotation matrix about unit ``axis`` by ``angle_rad`` (both tensors, differentiable)."""
    K = torch.stack([torch.stack([torch.zeros_like(axis[0]), -axis[2], axis[1]]),
                     torch.stack([axis[2], torch.zeros_like(axis[0]), -axis[0]]),
                     torch.stack([-axis[1], axis[0], torch.zeros_like(axis[0])])])
    I = torch.eye(3, dtype=axis.dtype, device=axis.device)
    return I + torch.sin(angle_rad) * K + (1 - torch.cos(angle_rad)) * (K @ K)


def _arc_fraction(points):
    seg = torch.linalg.norm(points[1:] - points[:-1], dim=1)
    s = torch.cat([torch.zeros(1, dtype=points.dtype, device=points.device), torch.cumsum(seg, 0)])
    return s / (s[-1] + 1e-9), s[-1]


class Envelope:
    """A tree with its parameter vector: ``apply(theta)`` gives the edited woody organs' points and radii. ``traced``
    scales the bounds of every organ not in ``free`` by ``TRACED_BOUND_SCALE``."""

    def __init__(self, tree: Tree, traced: bool = True, free: set | None = None, device="cpu", dtype=torch.float64):
        self.tree = tree
        self.device, self.dtype = device, dtype
        w = woody_lists(tree)
        self.ids = w["ids"]
        self.n = len(self.ids)
        self.points = [torch.tensor(p, device=device, dtype=dtype) for p in w["points"]]
        self.radii = [torch.tensor(r, device=device, dtype=dtype) for r in w["radii"]]
        self.level = w["level"]
        self.parent = w["parent"]
        self.attach_index = w["attach_index"]
        self.z = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
        # per-branch elevation axis from the original chord: positive elevation raises the tip
        self.elev_axis = []
        for i in range(self.n):
            c = self.points[i][-1] - self.points[i][0]
            h = torch.cross(c, self.z, dim=0)
            self.elev_axis.append(_unit(h) if torch.linalg.norm(h) > 1e-6 else torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype))
        self.names = list(GLOBAL_NAMES) + [f"b{i}_{n}" for i in range(1, self.n) for n in BRANCH_NAMES]
        free = set(free or ())
        self.is_traced = bool(traced)
        self.traced = [bool(traced) and k not in free for k in self.ids]
        bounds = list(GLOBAL_BOUNDS)
        for i in range(1, self.n):
            bounds += [v * (TRACED_BOUND_SCALE if self.traced[i] else 1.0) for v in BRANCH_BOUNDS]
        self.bound = torch.tensor(bounds, device=device, dtype=dtype)
        self.n_params = len(self.names)

    # ------------------------------------------------------------- parameters
    def theta(self, u: torch.Tensor) -> torch.Tensor:
        """Unconstrained ``u`` -> bounded parameters (hard bounds through a scaled tanh, with ``u = 0`` the identity)."""
        return self.bound * torch.tanh(u)

    def identity(self) -> torch.Tensor:
        return torch.zeros(self.n_params, device=self.device, dtype=self.dtype)

    def branch_params(self, theta: torch.Tensor, i: int) -> torch.Tensor:
        k = len(GLOBAL_NAMES) + (i - 1) * len(BRANCH_NAMES)
        return theta[k:k + len(BRANCH_NAMES)]

    # ------------------------------------------------------------------ apply
    def apply(self, theta: torch.Tensor):
        """Edited ``(points, radii)`` lists in the tree frame (root at the origin, Z up)."""
        g = theta[: len(GLOBAL_NAMES)]
        deg = math.pi / 180.0
        s_h = torch.exp(g[1])
        base0 = self.points[0][0]
        base = base0 + torch.stack([g[2], g[3], torch.zeros_like(g[2])])
        R_lean = rodrigues(torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=self.dtype), g[4] * deg) @ \
            rodrigues(torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=self.dtype), g[5] * deg)
        R_g = rodrigues(self.z, g[0] * deg) @ R_lean
        new_points = [None] * self.n
        R_acc = [None] * self.n
        new_points[0] = base + (s_h * (self.points[0] - base0)) @ R_g.T
        R_acc[0] = R_g
        for i in range(1, self.n):
            p = self.parent[i]
            a_new = new_points[p][self.attach_index[i]]
            daz, delev, log_len, droop = self.branch_params(theta, i)
            q = self.points[i] - self.points[i][0]
            t, L = _arc_fraction(self.points[i])
            q = q * (s_h * torch.exp(log_len))
            q = q - torch.outer(droop * L * s_h * t ** 2, self.z)  # quadratic droop along the branch
            R_i = rodrigues(self.z, daz * deg) @ rodrigues(self.elev_axis[i], delev * deg)
            R_tot = R_acc[p] @ R_i
            new_points[i] = a_new + q @ R_tot.T
            R_acc[i] = R_tot
        new_radii = [r * s_h for r in self.radii]
        return new_points, new_radii

    def to_tree(self, theta: torch.Tensor) -> Tree:
        """The tree with the edited geometry (an intermediate tree: the same organs, ids and attachments)."""
        points, radii = self.apply(theta)
        out = self.tree.copy()
        for i, k in enumerate(self.ids):
            out.set_geometry(k, points[i].detach().cpu().numpy().round(6), radii[i].detach().cpu().numpy().round(6))
        # children hang on a parent node (attach_index): write that node's fraction as at
        for i, k in enumerate(self.ids):
            p = self.parent[i]
            if p is not None:
                out.organs[k]["at"] = fraction_at(out.pts(self.ids[p]), out.base(k))
        return out

    def parameters(self, theta: torch.Tensor) -> dict:
        return {n: float(v) for n, v in zip(self.names, theta.detach().cpu().numpy())}


# ---------------------------------------------------------------------- gates
TURN_WINDOW_M = 0.05     #: a centreline's turn at a point is the angle between the chords this long before and after it
TURN_STEPS = 10          #: ... taken every this-th of the window along it


def _turn_angles(points: np.ndarray) -> np.ndarray:
    """The centreline's turns (deg). At every tenth of a window along it, the turn is the angle between the chord of
    ``TURN_WINDOW_M`` that ends there and the one that starts there. The window is a third of the centreline's length
    when that is shorter, so a short branch is measured the same way before and after it grows. The window is a length
    and the steps are fine, so the largest turn is a property of the shape, not of how the centreline is sampled. Empty
    below 1 cm."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 0.01:
        return np.zeros(0)
    w = min(TURN_WINDOW_M, s[-1] / 3.0)
    t = np.arange(w, s[-1] - w + 1e-9, w / TURN_STEPS)
    at = lambda u: np.stack([np.interp(u, s, points[:, k]) for k in range(3)], 1)
    d0, d1 = at(t) - at(t - w), at(t + w) - at(t)
    cosang = (d0 * d1).sum(1) / np.maximum(np.linalg.norm(d0, axis=1) * np.linalg.norm(d1, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def _volume(points: np.ndarray, radii: np.ndarray) -> float:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    r = 0.5 * (radii[1:] + radii[:-1])
    return float(np.sum(math.pi * r ** 2 * seg))


def gates(new: Tree, orig: Tree, traced: bool = True) -> dict:
    """Check a refined tree against its original. ``ok`` is False when any gate fails (``failed`` names them)."""
    w1, w0 = woody_lists(new), woody_lists(orig)
    P1, R1 = w1["points"], w1["radii"]
    P0, R0 = w0["points"], w0["radii"]
    failed, m = [], {}
    m["base_xy_m"] = float(np.linalg.norm(P1[0][0][:2] - P0[0][0][:2]))
    m["base_z_m"] = float(abs(P1[0][0][2] - P0[0][0][2]))
    if m["base_xy_m"] > GATES["base_xy_m"]:
        failed.append("base_xy")
    if m["base_z_m"] > GATES["base_z_m"]:
        failed.append("base_z")

    def tilt(P):
        c = P[-1] - P[0]
        return float(np.degrees(np.arctan2(np.hypot(c[0], c[1]), max(c[2], 1e-9))))

    m["trunk_tilt_deg"], tilt0 = tilt(P1[0]), tilt(P0[0])
    # a traced trunk may lean, so only the change is gated
    absolute = not traced
    if (absolute and m["trunk_tilt_deg"] > GATES["trunk_tilt_deg"]) or abs(m["trunk_tilt_deg"] - tilt0) > GATES["trunk_tilt_change_deg"]:
        failed.append("trunk_tilt")
    lowest = lambda Ps: float(min(P[1:, 2].min() for P in Ps[1:])) if len(Ps) > 1 else float("inf")
    m["min_branch_z_m"], m["min_branch_z_before_m"] = lowest(P1), lowest(P0)
    # a branch traced near the ground is the tree's own: the gate is on the refinement lowering one, not on where it started
    if m["min_branch_z_m"] < min(GATES["min_branch_z_m"], m["min_branch_z_before_m"] - GATES["min_branch_z_drop_m"]):
        failed.append("below_ground")
    gaps, ratios, turns, turn_incr = [], [], [], []
    for i in range(len(P1)):
        p = w1["parent"][i]
        if p is not None:
            gaps.append(float(np.linalg.norm(P1[p][w1["attach_index"][i]] - P1[i][0])))
        L1 = np.linalg.norm(np.diff(P1[i], axis=0), axis=1).sum()
        L0 = np.linalg.norm(np.diff(P0[i], axis=0), axis=1).sum()
        ratios.append(float(L1 / max(L0, 1e-9)))
        t1, t0 = _turn_angles(P1[i]), _turn_angles(P0[i])
        if len(t1):
            turns.append(float(t1.max()))
            turn_incr.append(float(t1.max() - (t0.max() if len(t0) else 0.0)))
    m["attach_gap_m"] = float(max(gaps)) if gaps else 0.0
    if m["attach_gap_m"] > GATES["attach_gap_m"]:
        failed.append("attach_gap")
    m["length_ratio"] = [float(min(ratios)), float(max(ratios))]
    lo, hi = GATES["length_ratio"]
    if m["length_ratio"][0] < lo or m["length_ratio"][1] > hi:
        failed.append("length")
    m["turn_angle_deg"] = float(max(turns)) if turns else 0.0
    m["turn_angle_increase_deg"] = float(max(turn_incr)) if turn_incr else 0.0
    if m["turn_angle_deg"] > GATES["turn_angle_deg"] and m["turn_angle_increase_deg"] > GATES["turn_angle_increase_deg"]:
        failed.append("kink")
    top1, top0 = max(P[:, 2].max() for P in P1), max(P[:, 2].max() for P in P0)
    m["top_ratio"] = float(top1 / max(top0, 1e-9))
    if not (GATES["top_ratio"][0] <= m["top_ratio"] <= GATES["top_ratio"][1]):
        failed.append("top")
    m["volume_ratio"] = float(sum(_volume(p, r) for p, r in zip(P1, R1)) / max(sum(_volume(p, r) for p, r in zip(P0, R0)), 1e-12))
    if not (GATES["volume_ratio"][0] <= m["volume_ratio"] <= GATES["volume_ratio"][1]):
        failed.append("volume")
    failed += physics_checks(new, m)
    return {"ok": not failed, "failed": failed, "metrics": m}


def physics_checks(tree: Tree, m: dict) -> list:
    """Write the static physics checks of the tree (bare wood, the builder's defaults) into ``m``. Returns the gates
    they fail under ``GATES`` (none while the limits are None)."""
    from ltreesim.tree_physics import feasibility
    failed = []
    try:
        f = feasibility(tree)
    except Exception as exc:  # noqa: BLE001  (a tree the builder cannot segment is reported, not refused, here)
        m["physics"] = {"error": str(exc)}
        return failed
    m["physics"] = {k: f[k] for k in ("over_rupture_joints", "unstable_joints", "clamped_joints",
                                        "max_rupture_margin", "max_stability_ratio", "max_drive_target_deg", "joints")}
    for key, name in (("physics_over_rupture_joints", "physics_rupture"), ("physics_unstable_joints", "physics_unstable")):
        limit = GATES.get(key)
        if limit is not None and f[key.replace("physics_", "")] > limit:
            failed.append(name)
    return failed


# ---------------------------------------------------------------------- sampling
def surface_samples(points: list, radii: list, step_m: float = 0.01, min_radius_m: float = 0.0):
    """Centreline samples every ``step_m`` with their radii, for the Chamfer term: ``(N, 3)`` and ``(N,)`` tensors."""
    out_p, out_r = [], []
    for p, r in zip(points, radii):
        if len(p) < 2:
            continue
        seg = torch.linalg.norm(p[1:] - p[:-1], dim=1)
        s = torch.cat([torch.zeros(1, dtype=p.dtype, device=p.device), torch.cumsum(seg, 0)])
        L = s[-1]
        n = max(int(torch.ceil(L / step_m).item()), 1) + 1
        t = torch.linspace(0.0, float(L), n, dtype=p.dtype, device=p.device)
        # piecewise-linear interpolation along the arc length, differentiable w.r.t. the points
        idx = torch.searchsorted(s.detach(), t.detach(), right=True).clamp(1, len(s) - 1)
        s0, s1 = s[idx - 1], s[idx]
        w = ((t - s0) / (s1 - s0 + 1e-12)).clamp(0, 1)
        q = p[idx - 1] * (1 - w)[:, None] + p[idx] * w[:, None]
        rr = r[idx - 1] * (1 - w) + r[idx] * w
        keep = rr >= min_radius_m
        out_p.append(q[keep])
        out_r.append(rr[keep])
    return torch.cat(out_p), torch.cat(out_r)
