"""Loads and break rules for the simulation drivers: wind, leaf flutter, fruit fall and branch break (numpy only).

``GustyWind`` and ``drag_forces`` give the wind load on the capsule links: a mean wind with Ornstein-Uhlenbeck
gusts and quadratic drag. The ``flutter_*`` functions give the kinematic leaf flutter that the wind driver poses each
frame. ``StemMonitor`` and ``BranchMonitor`` apply the fruit fall and branch break rules. The module is used by
``ltreesim/tools/simulate_wind.py`` and imports without Isaac.
"""

from __future__ import annotations

import math

import numpy as np

RHO_AIR = 1.225  # kg/m^3


class GustyWind:
    """Mean wind + Ornstein-Uhlenbeck gusts (vertical component damped x0.2).

    ``direction_deg`` is the compass-free bearing in the XY plane: 0 blows
    along +X, 90 along +Y. Set it with :meth:`set_direction` to steer the wind
    mid-run without discarding the gust state.
    """

    def __init__(self, speed: float, direction_deg: float, gust: float,
                 tau: float, rng):
        self.speed = float(speed)
        self.gust = float(gust)
        self.tau = max(float(tau), 1e-3)
        self.rng = rng
        self.g = np.zeros(3)
        self.set_direction(direction_deg)

    def set_direction(self, direction_deg: float, speed: float | None = None):
        if speed is not None:
            self.speed = float(speed)
        self.direction_deg = float(direction_deg)
        a = math.radians(self.direction_deg)
        self.mean = np.array([self.speed * math.cos(a),
                              self.speed * math.sin(a), 0.0])
        self.sigma = np.array([self.gust * self.speed, self.gust * self.speed,
                               0.2 * self.gust * self.speed])
        return self

    def step(self, dt: float) -> np.ndarray:
        """Advance the gust process one step and return the wind vector [m/s]."""
        self.g += (-(self.g / self.tau) * dt
                   + self.sigma * math.sqrt(2.0 * dt / self.tau)
                   * self.rng.standard_normal(3))
        return self.mean + self.g


def link_axes(transforms: np.ndarray) -> np.ndarray:
    """Unit +X axis (capsule direction) of each link from its quaternion (x y z w)."""
    q = transforms[:, 3:7]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z),
                     2 * (x * z - w * y)], axis=1)


def tip_points(transforms: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """World position of each link's distal end (origin is the capsule centre)."""
    return transforms[:, :3] + link_axes(transforms) * (0.5 * lengths)[:, None]


def rotate_local(transforms: np.ndarray, v_local: np.ndarray) -> np.ndarray:
    """Rotate per-body local vectors ``v_local[N, 3]`` by the bodies' quaternions (x y z w)."""
    q = transforms[:, 3:7]
    u, w = q[:, :3], q[:, 3]
    v = np.asarray(v_local, dtype=float)
    c1 = np.cross(u, v)
    return v + 2.0 * w[:, None] * c1 + 2.0 * np.cross(u, c1)


def local_points(transforms: np.ndarray, p_local: np.ndarray) -> np.ndarray:
    """World position of per-body local points."""
    return transforms[:, :3] + rotate_local(transforms, p_local)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` of quaternions (x y z w), row by row."""
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    av, aw, bv, bw = a[:, :3], a[:, 3:4], b[:, :3], b[:, 3:4]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - np.sum(av * bv, axis=1, keepdims=True)], axis=1)


def joint_bending(parent_transforms, child_transforms, rot0, rot1) -> np.ndarray:
    """Bending [rad] about the two swing axes of D6 joints, from the poses of the links they join: ``(n, 2)``.

    For a joint that is not part of an articulation (a releasable branch joint), PhysX reports no joint position, so
    it is read off the links. ``parent_transforms`` and ``child_transforms`` are the ``(n, 7)`` poses of the two links
    (position, quaternion x y z w), and ``rot0`` and ``rot1`` are the joint's local frame rotations on them (x y z w).
    The joint rotation is the child frame seen from the parent frame. With the twist about x locked, the y and z
    components of its rotation vector are the two bending angles, in the convention of the drive targets.
    """
    f0 = quat_multiply(np.asarray(parent_transforms, dtype=float).reshape(-1, 7)[:, 3:7], rot0)
    f1 = quat_multiply(np.asarray(child_transforms, dtype=float).reshape(-1, 7)[:, 3:7], rot1)
    r = quat_multiply(f0 * np.array([-1.0, -1.0, -1.0, 1.0]), f1)
    r = np.where(r[:, 3:4] < 0.0, -r, r)                     # the short way round
    s = np.linalg.norm(r[:, :3], axis=1)
    angle = 2.0 * np.arctan2(s, r[:, 3])
    scale = np.where(s > 1e-12, angle / np.maximum(s, 1e-12), 2.0)
    return (r[:, :3] * scale[:, None])[:, 1:3]


def drag_forces(transforms, velocities, radii, lengths, extra_area, v_wind, cd,
                masses=None, dt=None, impulse_fraction: float = 0.5):
    """Quadratic drag per capsule link from the relative wind.

    The force is applied explicitly for one physics step, so it is capped at
    ``impulse_fraction`` of the impulse that would cancel the relative
    velocity (``m |v_rel| / dt``): quadratic drag on a gram-scale twig would
    otherwise over-correct and blow up.
    """
    axis = link_axes(transforms)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    lengths = np.asarray(lengths, dtype=float).reshape(-1)
    extra_area = np.asarray(extra_area, dtype=float).reshape(-1)
    if masses is not None:
        masses = np.asarray(masses, dtype=float).reshape(-1)
    v_rel = v_wind[None, :] - velocities[:, :3]
    speed = np.linalg.norm(v_rel, axis=1)
    safe = np.where(speed > 1e-6, speed, 1.0)
    cos_t = np.einsum("ij,ij->i", axis, v_rel) / safe
    cos_t = np.clip(cos_t, -1.0, 1.0)
    sin_t = np.sqrt(1.0 - cos_t * cos_t)
    area = (2.0 * radii * lengths * sin_t
            + math.pi * radii * radii * np.abs(cos_t) + extra_area)
    # Drag from a clamped speed: a link already moving absurdly fast
    # (numerical trouble) must not receive an absurd force on top.
    v_max = float(np.linalg.norm(v_wind)) + 10.0
    v_eff = np.minimum(speed, v_max)
    mag = 0.5 * RHO_AIR * cd * area * v_eff * v_eff
    forces = (mag / safe)[:, None] * v_rel
    if masses is not None and dt:
        cap = impulse_fraction * masses * np.minimum(speed, v_max) / dt
        norm = np.linalg.norm(forces, axis=1)
        forces *= np.minimum(1.0, cap / np.maximum(norm, 1e-12))[:, None]
    forces[speed <= 1e-6] = 0.0
    return forces


# ----------------------------------------------------------------- flutter
#
# Kinematic leaf flutter: leaves are not physics bodies. The wind driver poses
# them each frame from time and the local wind speed. Every leaf rocks about
# its petiole hinge on three axes (flap across the blade, twist along it, yaw
# about its normal) with its own frequency and phases.

FLUTTER_FREQ_HZ = (2.5, 5.5)          # per-leaf base frequency range
FLUTTER_AMP_RAD = 0.30                # flap amplitude in strong wind (~17 deg)
FLUTTER_U_REF = 6.0                   # wind speed [m/s] at which the amplitude reaches half
FLUTTER_AXIS_AMP = (1.0, 0.5, 0.25)   # flap, twist, yaw: x FLUTTER_AMP_RAD
FLUTTER_AXIS_FREQ = (1.0, 1.6, 0.8)   # flap, twist, yaw: x the leaf's base frequency


def flutter_traits(n_leaves: int, seed: int):
    """Per-leaf base frequency [Hz] and one phase [rad] per axis (deterministic per seed)."""
    rng = np.random.default_rng(int(seed) * 7654321 + 11)
    freq = rng.uniform(*FLUTTER_FREQ_HZ, n_leaves)
    phases = tuple(rng.uniform(0.0, 2.0 * np.pi, n_leaves) for _ in FLUTTER_AXIS_AMP)
    return freq, phases


def flutter_angles(t: float, speed, freq, phase,
                   amp: float = FLUTTER_AMP_RAD, u_ref: float = FLUTTER_U_REF) -> np.ndarray:
    """Angle per leaf [rad]: the amplitude grows with the local wind speed and saturates (zero in calm air)."""
    u2 = np.square(np.asarray(speed, dtype=float))
    return amp * u2 / (u_ref * u_ref + u2) * np.sin(2.0 * np.pi * np.asarray(freq) * t + phase)


def flutter_frames(rest: np.ndarray, hinge: np.ndarray, axis: np.ndarray, vertex_leaf: np.ndarray):
    """Per-leaf orthonormal (flap, twist, yaw) axes from the authored hinge data.

    Flap is the authored ``orchard:flutterAxis`` (across the blade). Twist is the hinge-to-centroid direction
    orthogonalised against flap. Yaw is flap x twist. All three are unit vectors in the link frame.
    """
    n = len(hinge)
    a1 = np.asarray(axis, dtype=float)
    a1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True).clip(1e-9)
    cent = np.zeros((n, 3))
    cnt = np.zeros(n)
    np.add.at(cent, vertex_leaf, np.asarray(rest, dtype=float))
    np.add.at(cnt, vertex_leaf, 1.0)
    cent /= np.maximum(cnt, 1.0)[:, None]
    d = cent - np.asarray(hinge, dtype=float)
    d -= a1 * np.einsum("ij,ij->i", a1, d)[:, None]
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    fb = np.cross(a1, np.array([0.0, 0.0, 1.0]))            # degenerate fallback
    fb_n = np.linalg.norm(fb, axis=1, keepdims=True)
    fb = np.where(fb_n > 1e-8, fb / fb_n.clip(1e-9), np.array([1.0, 0.0, 0.0]))
    a2 = np.where(nrm > 1e-8, d / nrm.clip(1e-9), fb)
    a3 = np.cross(a1, a2)
    return a1, a2, a3


def _rotation_matrices(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """[N,3,3] Rodrigues rotation matrices about unit ``axis`` by ``theta``."""
    a = np.asarray(axis, dtype=float)
    th = np.asarray(theta, dtype=float)
    c, s = np.cos(th), np.sin(th)
    C = 1.0 - c
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    R = np.empty((len(a), 3, 3))
    R[:, 0, 0] = c + x * x * C
    R[:, 0, 1] = x * y * C - z * s
    R[:, 0, 2] = x * z * C + y * s
    R[:, 1, 0] = y * x * C + z * s
    R[:, 1, 1] = c + y * y * C
    R[:, 1, 2] = y * z * C - x * s
    R[:, 2, 0] = z * x * C - y * s
    R[:, 2, 1] = z * y * C + x * s
    R[:, 2, 2] = c + z * z * C
    return R


def flutter_points(rest: np.ndarray, hinge: np.ndarray, axes, vertex_leaf: np.ndarray, thetas) -> np.ndarray:
    """Rotate every leaf's vertices about its hinge: one rotation per axis, composed in order."""
    n = len(hinge)
    R = np.tile(np.eye(3), (n, 1, 1))
    for a, th in zip(axes, thetas):
        R = _rotation_matrices(a, th) @ R
    h = np.asarray(hinge, dtype=float)[vertex_leaf]
    rel = np.asarray(rest, dtype=float) - h
    return h + np.einsum("nij,nj->ni", R[vertex_leaf], rel)


def flutter_pose(t: float, speed, rest, hinge, axes, vertex_leaf, freq, phases) -> np.ndarray:
    """The leaves' vertices at time ``t`` under the local wind ``speed`` [m/s] per leaf."""
    thetas = [flutter_angles(t, speed, freq * fm, ph, amp=FLUTTER_AMP_RAD * am)
              for am, fm, ph in zip(FLUTTER_AXIS_AMP, FLUTTER_AXIS_FREQ, phases)]
    return flutter_points(rest, hinge, axes, vertex_leaf, thetas)


# ------------------------------------------------------------ stem retention
#
# Sustained-force detachment, the fruit fall rule. The driver estimates the
# stem force from the apple's own dynamics, so no joint-force readback is
# needed. The estimate is F_stem = m (dv/dt - g) - F_applied, where
# F_applied is the drag (and any other force) the driver itself put on the
# apple last step. PhysX's one-step breakForce is the ceiling for a hard
# yank.


def load_share(t: float, seconds: float, floor: float = 1e-3) -> float:
    """The share of a load that is on at time ``t`` [s] when the load comes on over ``seconds`` by a smooth step
    (3x^2 - 2x^3, so neither the load nor its rate jumps at either end). It is 1 without a ramp or after it. ``floor``
    is the least share returned (for a caller that scales a mass, which must stay positive)."""
    if seconds <= 0.0 or t >= seconds:
        return 1.0
    x = max(float(t), 0.0) / float(seconds)
    return max(float(floor), x * x * (3.0 - 2.0 * x))


def grown_size(t: float, seconds: float, start, end):
    """The diameter of a growing apple at time ``t`` [s], as a multiple of the diameter it was built with. It follows a
    smooth step (as ``load_share``) from ``start`` at t = 0 to ``end`` at ``seconds`` and is ``end`` without a growth or
    after it. Its volume, and with it its weight, goes with the cube. ``start`` and ``end`` are numbers or arrays with
    one entry per apple (apples that grow at different rates), and the result has their shape."""
    one = np.ndim(start) == 0 and np.ndim(end) == 0
    if seconds <= 0.0 or t >= seconds:
        return float(end) if one else np.broadcast_to(np.asarray(end, dtype=float), np.broadcast(start, end).shape).copy()
    x = max(float(t), 0.0) / float(seconds)
    k = x * x * (3.0 - 2.0 * x)
    if one:
        return float(start) + (float(end) - float(start)) * k
    return np.asarray(start, dtype=float) + (np.asarray(end, dtype=float) - np.asarray(start, dtype=float)) * k


class StemMonitor:
    """Per-apple stem-force estimate and hold-time accounting for the fruit fall rule.

    ``masses`` [kg], ``retention`` [N] and ``hold_s`` [s] are per apple, and ``gravity`` is the scene's gravity vector.
    Call :meth:`update` once per physics step with the apples' current linear velocities, the step length and the
    external force the driver applied during the step that just finished. A broken apple is not judged again.
    """

    def __init__(self, masses, retention, hold_s, gravity=(0.0, 0.0, -9.81)):
        self.m = np.asarray(masses, dtype=float).reshape(-1)
        n = len(self.m)
        self.retention = np.broadcast_to(np.asarray(retention, dtype=float), (n,)).copy()
        self.hold = np.broadcast_to(np.asarray(hold_s, dtype=float), (n,)).copy()
        self.g = np.asarray(gravity, dtype=float).reshape(3)
        self.v_prev = None
        self.over_s = np.zeros(n)          # time the stem force has stayed above the retention force
        self.force = np.zeros(n)           # last stem-force estimate [N]
        self.peak = np.zeros(n)            # peak estimate per apple [N]
        self.broken = np.zeros(n, dtype=bool)

    def update(self, velocities, dt: float, applied=None) -> np.ndarray:
        """Advance one step and return the apple indices that break at this step (``int`` array)."""
        v = np.asarray(velocities, dtype=float)[:, :3]
        if self.v_prev is None or dt <= 0.0:
            self.v_prev = v.copy()
            return np.zeros(0, dtype=int)
        a = (v - self.v_prev) / float(dt)
        f_app = np.zeros_like(v) if applied is None else np.asarray(applied, dtype=float)[:, :3]
        f_stem = self.m[:, None] * (a - self.g[None, :]) - f_app
        self.v_prev = v.copy()
        self.force = np.linalg.norm(f_stem, axis=1)
        self.force[self.broken] = 0.0
        self.peak = np.maximum(self.peak, self.force)
        over = (self.force > self.retention) & ~self.broken
        self.over_s = np.where(over, self.over_s + float(dt), 0.0)
        new = np.where((self.over_s >= self.hold) & ~self.broken)[0]
        if len(new):
            self.broken[new] = True
            self.over_s[new] = 0.0
        return new

    @property
    def count(self) -> int:
        return int(self.broken.sum())


class BranchMonitor:
    """Per-joint bending against the rupture angle, with hold-time accounting, for the branch break rule.

    The bending ``Delta phi_j`` of a joint is the norm of ``position - target`` over its bending DOFs, and
    ``joint_of_dof`` gives the joint of every DOF. ``rupture_rad`` is the rupture angle per joint [rad]
    (``tree_physics``: ``rupture_angle_deg``), and a joint whose angle is not finite or not positive never breaks.
    ``hold_s`` is the hold time, so a one-step spike of the solver or of a contact breaks nothing. Call :meth:`update`
    once per physics step with the DOF positions and drive targets [rad]. A broken joint is not judged again.
    """

    def __init__(self, joint_of_dof, rupture_rad, hold_s: float = 0.1):
        self.joint = np.asarray(joint_of_dof, dtype=int).reshape(-1)
        self.rupture = np.asarray(rupture_rad, dtype=float).reshape(-1)
        n = len(self.rupture)
        self.can_break = np.isfinite(self.rupture) & (self.rupture > 0.0)
        self.hold = float(hold_s)
        self.over_s = np.zeros(n)          # time the bending has stayed at or above the rupture angle
        self.ratio = np.zeros(n)           # last bending / rupture angle
        self.peak = np.zeros(n)            # its peak per joint
        self.broken = np.zeros(n, dtype=bool)

    def update(self, positions, targets, dt: float) -> np.ndarray:
        """Advance one step and return the joint indices that break at this step (``int`` array)."""
        if dt <= 0.0:
            return np.zeros(0, dtype=int)
        e = np.asarray(positions, dtype=float).reshape(-1) - np.asarray(targets, dtype=float).reshape(-1)
        sq = np.zeros(len(self.rupture))
        np.add.at(sq, self.joint, e * e)
        self.ratio = np.where(self.can_break & ~self.broken, np.sqrt(sq) / np.where(self.can_break, self.rupture, 1.0), 0.0)
        self.peak = np.maximum(self.peak, self.ratio)
        self.over_s = np.where(self.ratio >= 1.0, self.over_s + float(dt), 0.0)
        new = np.where(self.over_s >= self.hold - 1e-12)[0]
        if len(new):
            self.broken[new] = True
            self.over_s[new] = 0.0
        return new

    @property
    def count(self) -> int:
        return int(self.broken.sum())
