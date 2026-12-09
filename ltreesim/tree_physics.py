"""Physics model: a tree as an articulated USD asset of rigid links and elastic joints.

Every present woody organ is cut into links (``ltreesim.links``), each a capsule rigid body with a D6 joint at its
base. The joints, their stiffness ``K_j`` and their sag-free rest angles ``phi*_j(a)`` are as that section defines
them. Fruits hang on their own stem joints (``ltreesim.fruits``). Two static checks judge every joint under its full
load, wood and fruit (``JointSpec.over_rupture``, ``JointSpec.unstable``).

The constants are those of green apple wood (``MaterialParams``). The tree file's ``physics`` header overrides the
material, solver and segmentation fields for one tree. An organ's ``phys`` overrides its own density, Young's
modulus, rupture stress and bend limit. The module requires only ``pxr`` (usd-core) and numpy, because PhysX
attributes are authored by name.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from .links import Segment, Segmentation, SegmentationConfig, segment_tree_budgeted
from .tree import Tree
from .usd import apply_named_api, color_material, matrix_to_quat, rest_frame_quat, rotate, set_attr

DEG_PER_RAD = 180.0 / math.pi
RAD_PER_DEG = math.pi / 180.0

#: Version of the authored physics. It is stamped on the asset (``orchard:builderVersion`` on the root prim,
#: ``meta.json["articulated"]``), and a cached asset built by another version is rebuilt.
BUILDER_VERSION = 8

#: Default material of the woody organ types (SI), green apple wood. A bending limit of None is the solver's ``bend_limit_deg``.
#: Buds and flowers carry no link and no mass. A fruit's density and stem joint are ``fruits.FruitPhysics``.
MATERIALS = {
    "trunk":  {"density_kg_m3": 850.0, "youngs_modulus_pa": 7.0e9, "rupture_stress_pa": 50.0e6, "bend_limit_deg": None},
    "branch": {"density_kg_m3": 850.0, "youngs_modulus_pa": 7.0e9, "rupture_stress_pa": 50.0e6, "bend_limit_deg": None},
}


def organ_material(tree: Tree, oid, material: "MaterialParams") -> dict:
    """The constants of one woody organ: ``MATERIALS`` for its type, the wood values of ``material``, then its own ``phys``."""
    o = tree[oid]
    values = dict(MATERIALS[o["type"]])
    if o["type"] in ("trunk", "branch"):
        values["density_kg_m3"] = material.wood_density_kg_m3
        values["youngs_modulus_pa"] = material.youngs_modulus_pa
        values["rupture_stress_pa"] = material.rupture_stress_pa
    for key, value in (o.get("phys") or {}).items():
        if key in values:
            values[key] = float(value)
    return values

STIFFNESS_MODELS = ("half_link", "full_link")
MASS_MODELS = ("frustum", "cylinder")
ORGAN_MASS_MODELS = ("mass", "com", "explicit")


@dataclass
class MaterialParams:
    """The joint model switches, then the wood and contact constants (SI)."""

    #: ``"half_link"`` (default): each joint carries ``int ds / (E I(s))`` over its own half-link and, inside an
    #: organ, the half-link before it, from the sampled radii. ``"full_link"``: ``E I(mean r) / l`` of the child link.
    stiffness_model: str = "half_link"
    #: ``"frustum"`` (default): ``rho pi int r(s)^2 ds`` over the sampled radii. ``"cylinder"``: ``rho pi r_mean^2 l``.
    mass_model: str = "frustum"
    #: Rest angles that cancel the gravity moment of the wood each joint carries, so the bare tree's shape is its
    #: static equilibrium (off = zero rest angles). Fruits are never compensated: their weight bends the branches.
    gravity_compensation: bool = True
    #: How the fixed apples lumped into a link enter its ``MassAPI`` (leaves have no mass). ``"mass"`` (default)
    #: authors only the total mass: PhysX keeps the weight at the link centre, which the static checks mirror.
    #: ``"com"`` also authors the centre of mass and ``"explicit"`` the inertia as well. This is exact, but the
    #: articulation solver is unstable with a heavy apple on a thin twig.
    organ_mass_model: str = "mass"
    youngs_modulus_pa: float = 7.0e9        # Pa, green apple wood
    wood_density_kg_m3: float = 850.0
    rupture_stress_pa: float = 50.0e6       # Pa, modulus of rupture: sets each joint's rupture angle (``over_rupture``)
    #: Optional radius floor for the stiffness integral only. 0 means none,
    #: but a 1e-4 m numerical guard always applies. The mass floor is separate.
    min_stiffness_radius_m: float = 0.0
    #: Joint-drive damping time [s], ``Kd = drive_damping_time_s * K_j``. Leave it at 0: any drive damping softens
    #: PhysX's implicit spring and inflates the static sag of light links. Dissipation comes from the damping of the
    #: links (``SolverParams.linear_damping``, ``angular_damping``), which leaves the statics untouched.
    drive_damping_time_s: float = 0.0
    min_mass_radius_m: float = 0.004       # m, radius floor r_m for the mass of thin twigs
    min_collision_radius_m: float = 0.0025  # m, floor for capsule radius
    static_friction: float = 0.6
    dynamic_friction: float = 0.5
    restitution: float = 0.05

    def validate(self) -> None:
        for name, allowed in (("stiffness_model", STIFFNESS_MODELS), ("mass_model", MASS_MODELS),
                              ("organ_mass_model", ORGAN_MASS_MODELS)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")


@dataclass
class SolverParams:
    position_iterations: int = 32
    velocity_iterations: int = 4
    max_depenetration_velocity: float = 1.0   # m/s
    contact_offset_m: float = 0.005             # m
    rest_offset_m: float = 0.0                  # m
    #: Velocity damping of every link [1/s]: the surrogate of the aerodynamic and material losses (``F = -c_v m v``).
    #: It acts on the links, not on the joint springs.
    linear_damping: float = 1.0
    angular_damping: float = 5.0
    #: Drive torque cap [N m]. It is finite because ``inf`` is not a safe PhysX value.
    max_joint_torque_nm: float = 1.0e6
    #: Per-joint bending limit [deg] on the driven axes. omni.physx only instantiates D6 swing drives on axes that
    #: also carry a LimitAPI.
    bend_limit_deg: float = 45.0
    #: Minimum joint-space inertia [kg m^2] of every bending joint (articulation mode only, via
    #: ``physxJoint:armature``). It keeps thin twigs stable under contact.
    min_joint_inertia_kg_m2: float = 3.0e-4
    #: The static bending angle of a joint's load (``M / K_j``, wood and fruits) is judged against the joint's rupture
    #: angle ``phi^r_j``. At ``rupture_warn_ratio * phi^r_j`` or more, with ``gravity_compensation`` on, the joint is
    #: flagged (``JointSpec.over_rupture``) because its radius is too thin for its load. The rest angle is only
    #: clipped at the numerical ceiling ``rest_angle_clamp_deg``, which must stay below ``bend_limit_deg``.
    rupture_warn_ratio: float = 1.0
    rest_angle_clamp_deg: float = 40.0
    #: Static stability: the rest angles make the authored pose an equilibrium but not necessarily a stable one. A
    #: subtree whose centre of mass sits above its joint is an inverted pendulum with gravitational stiffness
    #: ``k_g = (a.F)(d.a) - d.F`` per bending axis ``a`` (``d`` joint -> centre of mass, ``F = m g``), and the spring
    #: holds it only if ``K_j > k_g``. A joint with ``k_g / K_j >= stability_warn_ratio`` is flagged
    #: (``JointSpec.unstable``). This is a necessary condition per joint, not a proof for the chain.
    stability_warn_ratio: float = 1.0


@dataclass
class TreeBuildResult:
    root_path: str
    link_paths: list
    joint_paths: list
    tip_link_paths: list
    segments: list
    rest_tip_positions_world: np.ndarray
    filtered_pairs: list = field(default_factory=list)
    #: Joints kept out of the articulation so that the driver can break the branch beyond them off (``release_over_rupture``).
    releasable_joint_paths: list = field(default_factory=list)
    #: ``TreeStatics`` the joints were authored from (masses, moments, targets).
    statics: TreeStatics | None = None
    #: The segmentation rules used after link-budget coarsening.
    segmentation: Segmentation | None = None

    @property
    def warnings(self) -> list:
        return list(self.statics.warnings) if self.statics else []

    @property
    def max_drive_target_deg(self) -> float:
        return self.statics.max_drive_target_deg if self.statics else 0.0


# ------------------------------------------------------------------ formulas


def second_moment(radius: float) -> float:
    return math.pi * radius ** 4 / 4.0


def bending_stiffness(E: float, radius: float, length: float) -> float:
    """Bending stiffness ``E I / l`` of a uniform span [N m / rad]."""
    return E * second_moment(radius) / length


def rupture_torque(sigma_r: float, radius: float) -> float:
    """Bending moment at which the section reaches the rupture stress [N m]."""
    return sigma_r * math.pi * radius ** 3 / 4.0


def drive_gains_from_kp(kp_si: float, drive_damping_time_s: float):
    """(stiffness, damping) for ``UsdPhysics.DriveAPI`` (per degree) from ``K_j`` [N m / rad]."""
    return kp_si * RAD_PER_DEG, drive_damping_time_s * kp_si * RAD_PER_DEG


def bending_compliance(E: float, radii, length: float, min_radius: float = 1e-4) -> float:
    """Rotational compliance ``int ds / (E I(s))`` of a tapered span [rad / N m].

    ``radii`` are uniformly spaced samples from one end of the span to the
    other (``n`` samples = ``n - 1`` trapezoid intervals over ``length``).
    """
    r = np.maximum(np.asarray(radii, dtype=float).reshape(-1), min_radius)
    if r.size < 2:
        return float(length) / (E * second_moment(float(r[0])))
    inv_ei = 1.0 / (E * math.pi * r ** 4 / 4.0)
    dx = float(length) / (r.size - 1)
    return float(np.sum(0.5 * (inv_ei[1:] + inv_ei[:-1])) * dx)


def joint_stiffness(material: MaterialParams, parent: Segment | None, child: Segment, E: float | None = None) -> float:
    """Bending stiffness ``K_j`` [N m / rad] of the joint at the base of ``child`` (``E`` overrides the material's
    modulus).

    ``"half_link"``: the half-link compliance. ``chi_j`` is 1 when ``parent`` is the previous link of the same organ.
    It is 0 at the first joint of a branch, because the parent's own bending is carried by the parent's chain. For a
    uniform chain this gives ``EI/l`` at interior joints and ``2EI/l`` at the base, so a branch of ``n`` links sags
    ``2/n + (n-1)^2/n^2`` times the Euler-Bernoulli cantilever (1.11 at n=3, 1.01 at n=10).

    ``"full_link"``: ``E I(mean radius) / l`` of ``child``.
    """
    E = material.youngs_modulus_pa if E is None else float(E)
    if material.stiffness_model == "full_link":
        return bending_stiffness(E, child.radius, child.length)
    if material.stiffness_model != "half_link":
        raise ValueError(f"unknown stiffness_model {material.stiffness_model!r}")
    r_min = max(float(material.min_stiffness_radius_m), 1e-4)
    mid = len(child.radius_profile) // 2
    compliance = bending_compliance(E, child.radius_profile[: mid + 1], 0.5 * child.length, r_min)
    if parent is not None and parent.organ_id == child.organ_id:
        pm = len(parent.radius_profile) // 2
        compliance += bending_compliance(E, parent.radius_profile[pm:], 0.5 * parent.length, r_min)
    return 1.0 / compliance


def link_mass(density: float, radius: float, length: float) -> float:
    """Mass of a cylinder link (no end caps)."""
    return density * math.pi * radius ** 2 * length


def link_mass_profile(density: float, radii, length: float) -> float:
    """Mass of a tapered link, ``rho pi int r(s)^2 ds`` over uniform samples.

    The capsule caps are not counted, because the integral already covers the whole length of the link.
    """
    r = np.asarray(radii, dtype=float).reshape(-1)
    if r.size < 2:
        return link_mass(density, float(r[0]), length)
    r2 = r * r
    dx = float(length) / (r.size - 1)
    return float(density * math.pi * np.sum(0.5 * (r2[1:] + r2[:-1])) * dx)


def link_mass_for_segment(material: MaterialParams, seg: Segment, density: float | None = None) -> float:
    """Authored mass ``m_j`` of one link: the mass model with the radius floor ``r_m`` (``min_mass_radius_m``) applied.
    By default this is ``rho pi int max(r_j(s), r_m)^2 ds``. ``density`` overrides the wood's."""
    rho = material.wood_density_kg_m3 if density is None else float(density)
    if material.mass_model == "cylinder":
        return link_mass(rho, max(seg.radius, material.min_mass_radius_m), seg.length)
    if material.mass_model != "frustum":
        raise ValueError(f"unknown mass_model {material.mass_model!r}")
    radii = np.maximum(np.asarray(seg.radius_profile, dtype=float), material.min_mass_radius_m)
    return link_mass_profile(rho, radii, seg.length)


# ------------------------------------------------------------ joint statics


@dataclass
class JointSpec:
    """What the D6 joint at the base of link ``seg_id`` is authored from.

    Axes and moments are in the tree frame, the root Xform's local frame.
    Gravity is -Z there because the root carries only translate + rotateZ.
    """

    seg_id: int
    parent_id: int
    kp_si: float                 # bending stiffness K_j about either bending axis [N m / rad]
    axis_y: np.ndarray           # joint Y axis (unit)
    axis_z: np.ndarray           # joint Z axis (unit)
    moment_y: float              # gravity moment of everything the joint carries (wood and fruits), on axis_y [N m]
    moment_z: float
    target_y_deg: float          # rest angles phi*_j of the drives: they cancel the wood's moment only (0 without compensation)
    target_z_deg: float
    subtree_mass: float          # link + descendants (+ point and external masses) [kg]
    armature: float              # joint-space inertia top-up [kg m^2]
    clamped: bool = False
    bend_limit_deg: float = 45.0 # the organ's limit on the driven axes
    youngs_modulus_pa: float = 7.0e9
    rupture_stress_pa: float = 50.0e6
    #: Rupture: the bending moment that takes the section at the joint to the rupture stress, the joint angle it
    #: corresponds to (the rupture angle ``phi^r_j``), and how much of it the static moment of the full load uses
    #: (``>= 1``: the load cannot be carried).
    rupture_torque_nm: float = 0.0
    rupture_angle_deg: float = 0.0
    rupture_margin: float = 0.0
    over_rupture: bool = False
    #: Static stability: gravitational stiffness of the subtree about each
    #: bending axis [N m / rad] and its ratio to ``kp_si`` (``>= 1``: unstable).
    gravity_stiffness_y: float = 0.0
    gravity_stiffness_z: float = 0.0
    stability_ratio: float = 0.0
    unstable: bool = False
    #: The part of ``moment_y`` / ``moment_z`` that is the wood's own weight: what the rest angles cancel. The rest
    #: (the fruits) is not compensated and deflects the joint by ``(moment - wood_moment) / kp_si``.
    wood_moment_y: float = 0.0
    wood_moment_z: float = 0.0


@dataclass
class TreeStatics:
    """Per-link masses and per-joint specs of one tree at its authored pose."""

    link_mass: np.ndarray        # [kg] per segment id
    link_com: np.ndarray         # [m] per segment id, tree frame
    specs: list                  # JointSpec per segment id (None for the root link)
    warnings: list = field(default_factory=list)

    @property
    def max_drive_target_deg(self) -> float:
        return max((max(abs(s.target_y_deg), abs(s.target_z_deg))
                    for s in self.specs if s is not None), default=0.0)

    @property
    def clamped_joints(self) -> int:
        return sum(1 for s in self.specs if s is not None and s.clamped)

    @property
    def over_rupture_joints(self) -> int:
        """Joints whose load (wood and fruits) bends them past the rupture angle of their section."""
        return sum(1 for s in self.specs if s is not None and s.over_rupture)

    @property
    def unstable_joints(self) -> int:
        """Joints whose spring is weaker than the gravitational stiffness of the subtree they carry."""
        return sum(1 for s in self.specs if s is not None and s.unstable)

    @property
    def max_rupture_margin(self) -> float:
        return max((s.rupture_margin for s in self.specs if s is not None), default=0.0)

    @property
    def max_stability_ratio(self) -> float:
        return max((s.stability_ratio for s in self.specs if s is not None), default=0.0)

    def feasibility(self) -> dict:
        """The static checks of the tree as one record: joint counts, the worst margins and the offending joints."""
        worst = sorted((s for s in self.specs if s is not None and (s.over_rupture or s.unstable or s.clamped)),
                       key=lambda s: -max(s.rupture_margin, s.stability_ratio))
        return {
            "joints": sum(1 for s in self.specs if s is not None),
            "over_rupture_joints": self.over_rupture_joints,
            "unstable_joints": self.unstable_joints,
            "clamped_joints": self.clamped_joints,
            "max_drive_target_deg": round(self.max_drive_target_deg, 3),
            "max_rupture_margin": round(self.max_rupture_margin, 3),
            "max_stability_ratio": round(self.max_stability_ratio, 3),
            "feasible": not self.over_rupture_joints and not self.unstable_joints,
            "worst": [{"joint": s.seg_id, "rupture_margin": round(s.rupture_margin, 3),
                       "stability_ratio": round(s.stability_ratio, 3), "target_deg": round(max(abs(s.target_y_deg), abs(s.target_z_deg)), 2),
                       "clamped": s.clamped} for s in worst[:5]],
        }


def compute_joint_specs(
    segments: list,
    material: MaterialParams | None = None,
    solver: SolverParams | None = None,
    gravity: float = 9.81,
    point_masses: dict | None = None,
    articulation: bool = True,
    external_masses: dict | None = None,
    point_masses_at_link_centre: bool = False,
    organ_values: dict | None = None,
) -> TreeStatics:
    """Stiffness, gravity moment and rest angles for every non-root joint, with the two static checks.

    The rest angles are those of Sec. 3.4 of the paper, "Sag-free initialization", with the joint position
    ``b_j = seg.p0``. One pass from the tips to the trunk accumulates the mass and first moment of every subtree
    (``segment_tree`` guarantees ``parent_segment < id``). At the authored pose both joint frames coincide with the
    child link frame (``localRot0 = q_p^-1 q_c``, ``localRot1 = 1``), so the bending axes ``a`` are the link frame's
    Y and Z.

    Only the wood is compensated. ``point_masses`` maps a segment id to ``[(mass, position), ...]`` in the tree frame
    (organs lumped into that link). They are folded into the link's authored mass and centre of mass. With
    ``point_masses_at_link_centre`` their weight is taken at the link's midpoint, not at their position, which is
    what PhysX simulates when only ``physics:mass`` is authored. ``external_masses`` has the same form for loads that
    hang on the link as separate bodies (detachable apples). Both kinds enter the moments ``moment_y`` /
    ``moment_z`` and the two static checks (rupture, stability), which judge the loaded tree. They do not enter the
    rest angles, so a tree in fruit sags below its authored shape by ``(moment - wood_moment) / K_j`` at every joint.
    """
    material = material or MaterialParams()
    solver = solver or SolverParams()
    point_masses = point_masses or {}
    external_masses = external_masses or {}
    organ_values = organ_values or {}
    n = len(segments)
    link_m = np.zeros(n)
    link_com = np.zeros((n, 3))
    wood_m = np.zeros(n)                 # the wood alone: what the sag-free rest angles hold
    wood_first = np.zeros((n, 3))
    for seg in segments:
        m = link_mass_for_segment(material, seg, organ_values.get(seg.organ_id, {}).get("density_kg_m3"))
        mid = np.asarray(seg.midpoint, dtype=float)
        first = m * mid
        wood_m[seg.id] = m
        wood_first[seg.id] = first
        for pm, pos in point_masses.get(seg.id, ()):
            m += float(pm)
            first = first + float(pm) * (mid if point_masses_at_link_centre
                                         else np.asarray(pos, dtype=float))
        link_m[seg.id] = m
        link_com[seg.id] = first / m

    sub_m = link_m.copy()
    sub_first = link_m[:, None] * link_com
    for seg_id, loads in external_masses.items():
        for pm, pos in loads:
            sub_m[seg_id] += float(pm)
            sub_first[seg_id] += float(pm) * np.asarray(pos, dtype=float)
    for seg in reversed(segments):
        if seg.parent_segment is not None:
            sub_m[seg.parent_segment] += sub_m[seg.id]
            sub_first[seg.parent_segment] += sub_first[seg.id]
            wood_m[seg.parent_segment] += wood_m[seg.id]
            wood_first[seg.parent_segment] += wood_first[seg.id]

    g_vec = np.array([0.0, 0.0, -float(gravity)])
    clamp = float(solver.rest_angle_clamp_deg)
    specs: list = [None] * n
    warnings: list = []
    for seg in segments:
        if seg.parent_segment is None:
            continue
        parent = segments[seg.parent_segment]
        values = organ_values.get(seg.organ_id, {})
        kp = joint_stiffness(material, parent, seg, values.get("youngs_modulus_pa"))
        q = rest_frame_quat(seg.direction)
        axis_y = rotate(q, (0.0, 1.0, 0.0))
        axis_z = rotate(q, (0.0, 0.0, 1.0))
        com = sub_first[seg.id] / sub_m[seg.id]
        d = com - np.asarray(seg.p0, dtype=float)
        force = sub_m[seg.id] * g_vec
        moment = np.cross(d, force)                               # everything the joint carries
        m_y, m_z = float(moment @ axis_y), float(moment @ axis_z)
        wood_moment = np.cross(wood_first[seg.id] / wood_m[seg.id] - np.asarray(seg.p0, dtype=float), wood_m[seg.id] * g_vec)
        w_y, w_z = float(wood_moment @ axis_y), float(wood_moment @ axis_z)   # the wood alone: what the rest angle cancels
        # Rupture angle phi^r_j = sigma_r pi r_j(0)^3 / (4 K_j) of the section at the joint (radius at least 0.1 mm). It
        # is the moment that reaches the rupture stress, taken through this joint's compliance. The static bending
        # angle of the full load is compared with it below.
        sigma_r = float(values.get("rupture_stress_pa", material.rupture_stress_pa))
        r_joint = max(float(seg.radius_profile[0]), 1e-4)
        m_rupture = rupture_torque(sigma_r, r_joint)
        theta_r = m_rupture / kp
        needed = math.hypot(m_y, m_z) / kp                       # static bending angle of the full load [rad]
        rupture_margin = needed / theta_r if theta_r > 0 else float("inf")
        over_rupture = bool(material.gravity_compensation and rupture_margin >= solver.rupture_warn_ratio)
        # Static stability about each bending axis: d(moment.a)/d(theta) = (a.F)(d.a) - d.F.
        k_g = {}
        for name, axis in (("y", axis_y), ("z", axis_z)):
            k_g[name] = float((axis @ force) * (d @ axis) - d @ force)
        stability_ratio = max(k_g["y"], k_g["z"]) / kp
        unstable = bool(stability_ratio >= solver.stability_warn_ratio)
        t_y = t_z = 0.0
        clamped = False
        if material.gravity_compensation:
            t_y, t_z = -w_y / kp * DEG_PER_RAD, -w_z / kp * DEG_PER_RAD
            worst = max(abs(t_y), abs(t_z))
            where = f"J{seg.id} (organ {seg.organ_id}, level {seg.level}, r={r_joint * 1e3:.1f} mm, L={seg.length:.2f} m)"
            if worst > clamp:
                clamped = True
                t_y, t_z = float(np.clip(t_y, -clamp, clamp)), float(np.clip(t_z, -clamp, clamp))
                warnings.append(f"{where}: drive target {worst:.1f} deg clamped to {clamp:g} deg")
            if over_rupture:
                warnings.append(f"{where}: the load bends the joint by {math.degrees(needed):.1f} deg, {rupture_margin:.1f}x the rupture "
                                f"angle {math.degrees(theta_r):.1f} deg - the traced radius cannot carry its load")
        if unstable:
            warnings.append(f"J{seg.id} (organ {seg.organ_id}, level {seg.level}): gravitational stiffness "
                            f"{max(k_g.values()):.3g} N m/rad is {stability_ratio:.2f}x the spring {kp:.3g} N m/rad - "
                            f"the subtree above this joint is an inverted pendulum the spring cannot hold")
        armature = 0.0
        if articulation and solver.min_joint_inertia_kg_m2 > 0.0:
            # Joint-space inertia of the child link about the joint (rod about
            # its end). The armature tops it up to the floor.
            i_link = link_m[seg.id] * seg.length * seg.length / 3.0
            armature = max(0.0, solver.min_joint_inertia_kg_m2 - i_link)
        specs[seg.id] = JointSpec(
            seg_id=seg.id, parent_id=parent.id, kp_si=kp, axis_y=axis_y, axis_z=axis_z,
            moment_y=m_y, moment_z=m_z, target_y_deg=t_y, target_z_deg=t_z,
            subtree_mass=float(sub_m[seg.id]), armature=armature,
            clamped=clamped,
            bend_limit_deg=float(values["bend_limit_deg"]) if values.get("bend_limit_deg") is not None else float(solver.bend_limit_deg),
            youngs_modulus_pa=float(values.get("youngs_modulus_pa", material.youngs_modulus_pa)),
            rupture_stress_pa=sigma_r,
            rupture_torque_nm=float(m_rupture), rupture_angle_deg=float(math.degrees(theta_r)),
            rupture_margin=float(rupture_margin), over_rupture=over_rupture,
            gravity_stiffness_y=k_g["y"], gravity_stiffness_z=k_g["z"],
            stability_ratio=float(stability_ratio), unstable=unstable,
            wood_moment_y=w_y, wood_moment_z=w_z,
        )
    return TreeStatics(link_mass=link_m, link_com=link_com, specs=specs, warnings=warnings)


def feasibility(tree: Tree, material: MaterialParams | None = None, solver: SolverParams | None = None,
                seg_cfg: SegmentationConfig | None = None, gravity: float = 9.81, organ_loads=None) -> dict:
    """The static checks of a tree without authoring anything. The tree is segmented as the builder would and passed
    to ``compute_joint_specs``. Returns ``TreeStatics.feasibility()`` plus the link count. ``organ_loads`` is the
    builder's callback (apples), and without it the bare wood is checked. Cheap (numpy only): no stage and no Isaac."""
    material, solver, seg_cfg = apply_tree_physics(tree, material or MaterialParams(), solver or SolverParams(),
                                                   seg_cfg or SegmentationConfig())
    segmentation = segment_tree_budgeted(tree, seg_cfg)
    segments = segmentation.segments
    point_masses, external_masses = organ_loads(segments) if organ_loads else ({}, {})
    organ_values = {oid: organ_material(tree, oid, material) for oid in tree.woody()}
    statics = compute_joint_specs(segments, material, solver, gravity=gravity, point_masses=point_masses,
                                  external_masses=external_masses,
                                  point_masses_at_link_centre=material.organ_mass_model == "mass",
                                  organ_values=organ_values)
    out = statics.feasibility()
    out["links"] = len(segments)
    return out


def lumped_inertia(seg: Segment, wood_mass: float, extras_local) -> tuple:
    """Mass properties of a link carrying point masses, in the link frame.

    The wood is a solid cylinder of the link's mean radius about the link
    origin (its midpoint, X along the link). ``extras_local`` are
    ``[(mass, position), ...]`` in the link frame. Returns
    ``(total_mass, com_local, diagonal_inertia, principal_axes_quat)``:
    the inertia tensor about the combined centre of mass, eigen-decomposed
    the way ``UsdPhysics.MassAPI`` wants it.
    """
    r, L = float(seg.radius), float(seg.length)
    masses = [float(wood_mass)] + [float(m) for m, _ in extras_local]
    positions = [np.zeros(3)] + [np.asarray(p, dtype=float) for _, p in extras_local]
    total = float(sum(masses))
    com = sum(m * p for m, p in zip(masses, positions)) / total
    inertia = np.diag([0.5 * wood_mass * r * r,
                       wood_mass * (3 * r * r + L * L) / 12.0,
                       wood_mass * (3 * r * r + L * L) / 12.0])
    for m, p in zip(masses, positions):
        d = p - com
        inertia += m * (float(d @ d) * np.eye(3) - np.outer(d, d))
    inertia = 0.5 * (inertia + inertia.T)
    eigvals, eigvecs = np.linalg.eigh(inertia)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 2] *= -1.0
    return total, com, np.maximum(eigvals, 0.0), matrix_to_quat(eigvecs)


def chain_static_tip_deflection(segments: list, statics: TreeStatics, tip_id: int, compensated: bool = False) -> np.ndarray:
    """Linearised gravity deflection of ``segments[tip_id].p1`` [m]: without compensation, or with ``compensated``
    the sag left under the loads the rest angles do not cancel (the fruits).

    Every joint on the root-to-tip path rotates by ``M / K_j`` about the direction of its gravity moment and moves
    the tip by ``theta x (x_tip - b_j)``. For a uniform horizontal branch of ``n`` links under the half-link
    stiffness this is the closed form ``(2/n + (n-1)^2/n^2) q L^4 / 8EI``.
    """
    x_tip = np.asarray(segments[tip_id].p1, dtype=float)
    d = np.zeros(3)
    k = tip_id
    while segments[k].parent_segment is not None:
        spec = statics.specs[k]
        m_y, m_z = spec.moment_y, spec.moment_z
        if compensated:
            m_y, m_z = m_y - spec.wood_moment_y, m_z - spec.wood_moment_z
        theta = (m_y / spec.kp_si) * spec.axis_y + (m_z / spec.kp_si) * spec.axis_z
        d += np.cross(theta, x_tip - np.asarray(segments[k].p0, dtype=float))
        k = segments[k].parent_segment
    return d


# ----------------------------------------------------------------- geometry


def segment_distances(p0, p1, q0, q1) -> np.ndarray:
    """Closest distance between segment pairs (p0[i]-p1[i]) and (q0[i]-q1[i])."""
    p0, p1, q0, q1 = (np.asarray(a, dtype=float) for a in (p0, p1, q0, q1))
    u = p1 - p0
    v = q1 - q0
    w0 = p0 - q0
    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w0)
    e = np.einsum("ij,ij->i", v, w0)
    denom = a * c - b * b
    s = np.where(denom > 1e-14, (b * e - c * d) / np.where(denom > 1e-14, denom, 1), 0.0)
    s = np.clip(s, 0.0, 1.0)
    t = (b * s + e) / np.where(c > 1e-14, c, 1)
    # Re-clamp t and recompute s when t leaves [0, 1].
    t_clamped = np.clip(t, 0.0, 1.0)
    need = t != t_clamped
    if np.any(need):
        s2 = np.clip((b * t_clamped - d) / np.where(a > 1e-14, a, 1), 0.0, 1.0)
        s = np.where(need, s2, s)
        t = t_clamped
    closest = w0 + u * s[:, None] - v * t[:, None]
    return np.linalg.norm(closest, axis=1)


def rest_overlap_pairs(segments: list, margin: float = 0.002, min_radius: float = 0.0) -> list:
    """Link pairs whose capsules intersect at rest, excluding jointed pairs.

    Returned as ``(i, j)`` with ``i < j``. These get a
    ``UsdPhysics.FilteredPairsAPI`` entry so the tree does not start the
    simulation with contact impulses between a branch base and the trunk.
    ``min_radius`` is the collider radius floor (``MaterialParams.min_collision_radius_m``).
    """
    n = len(segments)
    if n < 2:
        return []
    idx_i, idx_j = np.triu_indices(n, k=1)
    p0 = np.array([s.p0 for s in segments])
    p1 = np.array([s.p1 for s in segments])
    r = np.maximum(np.array([s.radius for s in segments]), min_radius)
    dist = segment_distances(p0[idx_i], p1[idx_i], p0[idx_j], p1[idx_j])
    hit = dist < (r[idx_i] + r[idx_j] + margin)
    jointed = {(min(s.id, s.parent_segment), max(s.id, s.parent_segment))
               for s in segments if s.parent_segment is not None}
    pairs = []
    for i, j in zip(idx_i[hit], idx_j[hit]):
        key = (int(i), int(j))
        if key not in jointed:
            pairs.append(key)
    return pairs


# -------------------------------------------------------------- USD helpers


def create_wood_physics_material(stage: Usd.Stage, path: str, material: MaterialParams):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(material.static_friction)
    api.CreateDynamicFrictionAttr().Set(material.dynamic_friction)
    api.CreateRestitutionAttr().Set(material.restitution)
    return mat


def _bind_physics_material(prim: Usd.Prim, material: UsdShade.Material):
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def configure_physics_scene(stage: Usd.Stage, scene_path: str = "/World/physicsScene",
                            hz: int = 240, gpu: bool = False, gravity: float = 9.81,
                            solver_type: str = "TGS"):
    """Author the PhysX scene settings stiff joint chains need (TGS, 240 Hz)."""
    scene = UsdPhysics.Scene.Define(stage, scene_path)
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr().Set(float(gravity))
    prim = scene.GetPrim()
    apply_named_api(prim, "PhysxSceneAPI")
    set_attr(prim, "physxScene:solverType", Sdf.ValueTypeNames.Token, solver_type)
    set_attr(prim, "physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt, int(hz))
    set_attr(prim, "physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool, bool(gpu))
    set_attr(prim, "physxScene:enableStabilization", Sdf.ValueTypeNames.Bool, True)
    set_attr(prim, "physxScene:enableCCD", Sdf.ValueTypeNames.Bool, False)
    set_attr(prim, "physxScene:broadphaseType", Sdf.ValueTypeNames.Token,
              "GPU" if gpu else "MBP")
    return scene


def build_simple_ground(stage: Usd.Stage, path: str = "/World/Ground", size: float = 40.0,
                        physics_material_path: str | None = None):
    """A flat static collider (thin box) for standalone scenes."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
    xf.AddScaleOp().Set(Gf.Vec3f(size, size, 0.1))
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.38, 0.28)])
    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    apply_named_api(prim, "PhysxCollisionAPI")
    if physics_material_path:
        mat = UsdShade.Material.Get(stage, physics_material_path)
        if mat:
            _bind_physics_material(prim, mat)
    return cube


# ---------------------------------------------------------------- builder


def build_articulated_tree(
    stage: Usd.Stage,
    tree: Tree,
    root_path: str,
    position=(0.0, 0.0, 0.0),
    rotation_z: float = 0.0,
    material: MaterialParams | None = None,
    seg_cfg: SegmentationConfig | None = None,
    solver: SolverParams | None = None,
    physics_material_path: str = "/World/Looks/WoodPhysics",
    visual_color=(0.16, 0.10, 0.05),  # dark bark (displayColor, before lighting)
    articulation: bool = True,
    root_kinematic: bool = True,
    contact_reports: bool = True,
    source: str = "",
    gravity: float = 9.81,
    organ_loads=None,
    release_over_rupture: bool = False,
) -> TreeBuildResult:
    """Author one tree as capsule rigid bodies chained by elastic D6 joints.

    ``release_over_rupture`` (articulation mode) makes every joint that the static check finds beyond its rupture
    angle releasable. Such a joint is kept out of the articulation (``physics:excludeFromArticulation``,
    ``orchard:releasable``), so the branch beyond it is an articulation of its own that hangs on an ordinary D6 joint
    with the same spring. A driver can disable such a joint at run time, which no articulation joint allows, and the
    branch then falls (``ltreesim/tools/simulate_wind.py --branch-break``). Without it the asset is one articulation.

    Layout::

        <root_path>                 Xform: translate + rotateZ (no scale)
          links/L<k>                Xform + RigidBodyAPI + MassAPI
            geom                    Capsule (axis X) + CollisionAPI
          joints/J<k>               PhysicsJoint (D6) parent link -> link k
          joints/J_root             FixedJoint world -> L0 (articulation mode)

    ``articulation=True`` wraps the tree in a PhysX reduced-coordinate articulation (``UsdPhysics.ArticulationRootAPI``
    on the root, fixed base through ``J_root``). It solves the chain exactly with implicit joint drives, which stiff
    spring chains need. As free rigid bodies (``articulation=False``) the same joints converge slowly and sag too much.
    ``root_kinematic`` then anchors the trunk base by making the first link kinematic.

    ``gravity`` must match the scene's ``physxScene`` gravity magnitude: the rest angles are computed for it
    (``compute_joint_specs``).

    ``organ_loads(segments) -> (point_masses, external_masses)`` lets the caller attach the apples once the links
    are known. Point masses are lumped into their link (authored per ``material.organ_mass_model``). External masses
    only load the joints (bodies hung on the link by the caller afterwards).
    """
    material, solver, seg_cfg = apply_tree_physics(tree, material or MaterialParams(), solver or SolverParams(),
                                                   seg_cfg or SegmentationConfig())
    problems = tree.validate()
    if problems:
        raise ValueError("invalid tree: " + "; ".join(problems[:5]))
    segmentation = segment_tree_budgeted(tree, seg_cfg)
    segments = segmentation.segments
    seg_cfg = segmentation.config  # the rules actually used (provenance)
    if articulation:
        root_kinematic = False  # articulation links cannot be kinematic
    point_masses, external_masses = organ_loads(segments) if organ_loads else ({}, {})
    material.validate()
    organ_values = {oid: organ_material(tree, oid, material) for oid in tree.woody()}
    statics = compute_joint_specs(segments, material, solver, gravity=gravity,
                                  articulation=articulation, point_masses=point_masses,
                                  external_masses=external_masses,
                                  point_masses_at_link_centre=material.organ_mass_model == "mass",
                                  organ_values=organ_values)
    if not segmentation.budget_met:
        statics.warnings.insert(0, f"{len(segments)} links exceed the link budget of "
                                   f"{seg_cfg.max_links} after {segmentation.attempts} "
                                   f"coarsening rounds")

    if not UsdShade.Material.Get(stage, physics_material_path):
        create_wood_physics_material(stage, physics_material_path, material)
    phys_mat = UsdShade.Material.Get(stage, physics_material_path)
    bark_mat = color_material(stage, physics_material_path.rsplit("/", 1)[0], "Bark", visual_color, roughness=0.9)

    root = UsdGeom.Xform.Define(stage, root_path)
    root_xf = UsdGeom.Xformable(root)
    root_xf.ClearXformOpOrder()
    root_xf.AddTranslateOp().Set(Gf.Vec3d(*[float(c) for c in position]))
    if rotation_z:
        root_xf.AddRotateZOp().Set(float(rotation_z))
    root_prim = root.GetPrim()
    UsdGeom.Scope.Define(stage, f"{root_path}/links")
    UsdGeom.Scope.Define(stage, f"{root_path}/joints")

    rest_quats = [rest_frame_quat(seg.direction) for seg in segments]
    link_paths = [
        _author_link(stage, f"{root_path}/links/L{seg.id}", seg, rest_quats[seg.id], statics, point_masses.get(seg.id),
                     material, solver, root_kinematic, contact_reports, visual_color, phys_mat, bark_mat,
                     organ_values.get(seg.organ_id, {}).get("density_kg_m3"))
        for seg in segments]
    tip_paths = [link_paths[seg.id] for seg in segments if seg.is_tip]
    releasable = {seg.id for seg in segments if seg.parent_segment is not None and release_over_rupture and articulation
                  and statics.specs[seg.id].over_rupture}
    joint_paths = [
        _author_joint(stage, f"{root_path}/joints/J{seg.id}", seg, segments[seg.parent_segment], rest_quats,
                      link_paths, statics.specs[seg.id], material, solver, releasable=seg.id in releasable)
        for seg in segments if seg.parent_segment is not None]
    if articulation:
        joint_paths.insert(0, _author_articulation_root(stage, root_prim, f"{root_path}/joints/J_root", link_paths[0], solver))
    pairs = _filter_rest_contacts(stage, segments, link_paths, material,
                                  extra=[(seg_id, segments[seg_id].parent_segment) for seg_id in sorted(releasable)])
    releasable_paths = [f"{root_path}/joints/J{seg_id}" for seg_id in sorted(releasable)]
    _author_tree_attrs(root_prim, link_paths, tip_paths, source, articulation, material, seg_cfg,
                       segmentation, gravity, statics)

    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(root_prim)
    rest_tips = [list(m.Transform(Gf.Vec3d(*[float(c) for c in seg.p1]))) for seg in segments if seg.is_tip]
    return TreeBuildResult(
        root_path=root_path,
        link_paths=link_paths,
        joint_paths=joint_paths,
        tip_link_paths=tip_paths,
        segments=segments,
        rest_tip_positions_world=np.array(rest_tips) if rest_tips else np.zeros((0, 3)),
        filtered_pairs=pairs,
        releasable_joint_paths=releasable_paths,
        statics=statics,
        segmentation=segmentation,
    )


def apply_tree_physics(tree: Tree, material: MaterialParams, solver: SolverParams, seg_cfg: SegmentationConfig):
    """The tree-level ``physics`` header applied: ``{"material": {...}, "solver": {...}, "segmentation": {...}}`` with
    field overrides of the three dataclasses (unknown keys are an error). Returns new objects."""
    header = tree.physics or {}
    unknown = [k for k in header if k not in ("material", "solver", "segmentation")]
    if unknown:
        raise ValueError(f"tree physics header has unknown blocks {unknown}")
    out = []
    for name, obj in (("material", material), ("solver", solver), ("segmentation", seg_cfg)):
        over = dict(header.get(name) or {})
        bad = [k for k in over if k not in obj.__dataclass_fields__]
        if bad:
            raise ValueError(f"tree physics {name} has unknown fields {bad}")
        out.append(type(obj)(**{**asdict(obj), **over}))
    return tuple(out)


def _author_link(stage, path, seg, q, statics, extras, material, solver,
                 root_kinematic, contact_reports, visual_color, phys_mat, bark_mat, density=None) -> str:
    """One link: Xform at the segment midpoint, rigid body with its mass (organs lumped in when ``extras`` are given),
    PhysX body settings, bookkeeping attributes, and the capsule collider with its materials."""
    mid = seg.midpoint
    L = seg.length
    link = UsdGeom.Xform.Define(stage, path)
    xf = UsdGeom.Xformable(link)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), float(mid[2])))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q)
    prim = link.GetPrim()

    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    if seg.parent_segment is None and root_kinematic:
        body.CreateKinematicEnabledAttr().Set(True)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr().Set(float(statics.link_mass[seg.id]))
    if extras:
        # Organs lumped into this link: centre of mass (and inertia) of the
        # loaded link, depending on ``material.organ_mass_model``.
        R_inv = q.GetInverse()
        extras_local = [(m, rotate(R_inv, np.asarray(p, dtype=float) - mid))
                        for m, p in extras]
        wood = link_mass_for_segment(material, seg, density)
        total, com_local, diag, axes = lumped_inertia(seg, wood, extras_local)
        if material.organ_mass_model in ("explicit", "com"):
            mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(c) for c in com_local]))
        if material.organ_mass_model == "explicit":
            mass_api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(c) for c in diag]))
            mass_api.CreatePrincipalAxesAttr().Set(Gf.Quatf(axes))
        set_attr(prim, "orchard:organMass", Sdf.ValueTypeNames.Float,
                  float(total - wood), custom=True)
    apply_named_api(prim, "PhysxRigidBodyAPI")
    set_attr(prim, "physxRigidBody:solverPositionIterationCount",
              Sdf.ValueTypeNames.Int, solver.position_iterations)
    set_attr(prim, "physxRigidBody:solverVelocityIterationCount",
              Sdf.ValueTypeNames.Int, solver.velocity_iterations)
    set_attr(prim, "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float, 0.0)
    set_attr(prim, "physxRigidBody:maxDepenetrationVelocity",
              Sdf.ValueTypeNames.Float, solver.max_depenetration_velocity)
    set_attr(prim, "physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float,
              solver.linear_damping)
    set_attr(prim, "physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float,
              solver.angular_damping)
    if contact_reports:
        apply_named_api(prim, "PhysxContactReportAPI")
        set_attr(prim, "physxContactReport:threshold", Sdf.ValueTypeNames.Float, 0.0)
    set_attr(prim, "orchard:segmentId", Sdf.ValueTypeNames.Int, seg.id, custom=True)
    set_attr(prim, "orchard:organId", Sdf.ValueTypeNames.Int, seg.organ_id, custom=True)
    set_attr(prim, "orchard:level", Sdf.ValueTypeNames.Int, seg.level, custom=True)
    set_attr(prim, "orchard:segmentRadius", Sdf.ValueTypeNames.Float, seg.radius, custom=True)
    set_attr(prim, "orchard:segmentLength", Sdf.ValueTypeNames.Float, L, custom=True)
    set_attr(prim, "orchard:isTip", Sdf.ValueTypeNames.Bool, seg.is_tip, custom=True)

    # Capsule: the cylinder section is shortened so that the rounded caps stay
    # inside the segment span where possible. This keeps neighbours from overlapping.
    r_col = max(seg.radius, material.min_collision_radius_m)
    geom = UsdGeom.Capsule.Define(stage, f"{path}/geom")
    geom.CreateAxisAttr("X")
    geom.CreateRadiusAttr(float(r_col))
    geom.CreateHeightAttr(float(max(L - 2.0 * r_col, 0.5 * L)))
    geom.CreateDisplayColorAttr([Gf.Vec3f(*[float(c) for c in visual_color])])
    gprim = geom.GetPrim()
    UsdPhysics.CollisionAPI.Apply(gprim)
    apply_named_api(gprim, "PhysxCollisionAPI")
    set_attr(gprim, "physxCollision:contactOffset", Sdf.ValueTypeNames.Float,
              solver.contact_offset_m)
    set_attr(gprim, "physxCollision:restOffset", Sdf.ValueTypeNames.Float,
              solver.rest_offset_m)
    _bind_physics_material(gprim, phys_mat)
    UsdShade.MaterialBindingAPI.Apply(gprim).Bind(bark_mat)

    return path


def _author_joint(stage, jpath, seg, parent, rest_quats, link_paths, spec, material, solver, releasable: bool = False) -> str:
    """The D6 joint from ``parent`` to ``seg``: frames coincident at rest, translations and axial twist locked, the two
    bending axes driven with the stiffness ``K_j`` and the sag-free rest angle.

    A ``releasable`` joint is the same joint kept out of the articulation, so it can be disabled at run time (see
    ``build_articulated_tree``). The armature, which only an articulation joint has, is not authored on it."""
    q_p, q_c = rest_quats[parent.id], rest_quats[seg.id]
    attach_world = seg.p0
    local_pos0 = rotate(q_p.GetInverse(), attach_world - parent.midpoint)
    local_rot0 = (q_p.GetInverse() * q_c).GetNormalized()
    L = seg.length

    joint = UsdPhysics.Joint.Define(stage, jpath)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(link_paths[parent.id])])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(link_paths[seg.id])])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*[float(c) for c in local_pos0]))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(local_rot0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.5 * L, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateCollisionEnabledAttr().Set(False)
    jprim = joint.GetPrim()
    for axis in ("transX", "transY", "transZ", "rotX"):
        lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
        lim.CreateLowAttr().Set(1.0)    # low > high locks the axis
        lim.CreateHighAttr().Set(-1.0)
    kp_usd, kd_usd = drive_gains_from_kp(spec.kp_si, material.drive_damping_time_s)
    targets = {"rotY": spec.target_y_deg, "rotZ": spec.target_z_deg}
    for axis in ("rotY", "rotZ"):
        lim = UsdPhysics.LimitAPI.Apply(jprim, axis)
        lim.CreateLowAttr().Set(-float(spec.bend_limit_deg))
        lim.CreateHighAttr().Set(float(spec.bend_limit_deg))
        drive = UsdPhysics.DriveAPI.Apply(jprim, axis)
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(float(kp_usd))
        drive.CreateDampingAttr().Set(float(kd_usd))
        drive.CreateMaxForceAttr().Set(float(solver.max_joint_torque_nm))
        drive.CreateTargetPositionAttr().Set(float(targets[axis]))
    if releasable:
        joint.CreateExcludeFromArticulationAttr().Set(True)
        set_attr(jprim, "orchard:releasable", Sdf.ValueTypeNames.Bool, True, custom=True)
    elif spec.armature > 0.0:
        apply_named_api(jprim, "PhysxJointAPI")
        set_attr(jprim, "physxJoint:armature", Sdf.ValueTypeNames.Float, float(spec.armature))
    set_attr(jprim, "orchard:subtreeMass", Sdf.ValueTypeNames.Float,
              float(spec.subtree_mass), custom=True)
    set_attr(jprim, "orchard:gravityMomentY", Sdf.ValueTypeNames.Float,
              float(spec.moment_y), custom=True)
    set_attr(jprim, "orchard:gravityMomentZ", Sdf.ValueTypeNames.Float,
              float(spec.moment_z), custom=True)
    set_attr(jprim, "orchard:woodMomentY", Sdf.ValueTypeNames.Float, float(spec.wood_moment_y), custom=True)
    set_attr(jprim, "orchard:woodMomentZ", Sdf.ValueTypeNames.Float, float(spec.wood_moment_z), custom=True)
    set_attr(jprim, "orchard:driveTargetClamped", Sdf.ValueTypeNames.Bool,
              bool(spec.clamped), custom=True)
    set_attr(jprim, "orchard:segmentRadius", Sdf.ValueTypeNames.Float, seg.radius, custom=True)
    set_attr(jprim, "orchard:segmentLength", Sdf.ValueTypeNames.Float, L, custom=True)
    set_attr(jprim, "orchard:youngsModulus", Sdf.ValueTypeNames.Float, spec.youngs_modulus_pa, custom=True)
    set_attr(jprim, "orchard:ruptureStress", Sdf.ValueTypeNames.Float, spec.rupture_stress_pa, custom=True)
    set_attr(jprim, "orchard:ruptureTorque", Sdf.ValueTypeNames.Float, spec.rupture_torque_nm, custom=True)
    set_attr(jprim, "orchard:ruptureAngleDeg", Sdf.ValueTypeNames.Float, spec.rupture_angle_deg, custom=True)
    set_attr(jprim, "orchard:ruptureMargin", Sdf.ValueTypeNames.Float, spec.rupture_margin, custom=True)
    set_attr(jprim, "orchard:overRupture", Sdf.ValueTypeNames.Bool, bool(spec.over_rupture), custom=True)
    set_attr(jprim, "orchard:stabilityRatio", Sdf.ValueTypeNames.Float, spec.stability_ratio, custom=True)
    set_attr(jprim, "orchard:unstable", Sdf.ValueTypeNames.Bool, bool(spec.unstable), custom=True)
    set_attr(jprim, "orchard:kpSI", Sdf.ValueTypeNames.Float, spec.kp_si, custom=True)
    set_attr(jprim, "orchard:level", Sdf.ValueTypeNames.Int, seg.level, custom=True)
    set_attr(jprim, "orchard:organId", Sdf.ValueTypeNames.Int, seg.organ_id, custom=True)
    return jpath


def _author_articulation_root(stage, root_prim, jpath, l0_path, solver) -> str:
    """Fixed joint from the world to the first link, and the articulation root on the tree prim."""
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    l0_prim = stage.GetPrimAtPath(l0_path)
    m0 = xform_cache.GetLocalToWorldTransform(l0_prim)
    world_pos = m0.ExtractTranslation()
    world_rot = m0.ExtractRotationQuat().GetNormalized()
    root_joint = UsdPhysics.FixedJoint.Define(stage, jpath)
    root_joint.CreateBody1Rel().SetTargets([Sdf.Path(l0_path)])
    root_joint.CreateLocalPos0Attr().Set(Gf.Vec3f(world_pos[0], world_pos[1], world_pos[2]))
    root_joint.CreateLocalRot0Attr().Set(Gf.Quatf(world_rot))
    root_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    root_joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    UsdPhysics.ArticulationRootAPI.Apply(root_prim)
    apply_named_api(root_prim, "PhysxArticulationAPI")
    set_attr(root_prim, "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, True)
    set_attr(root_prim, "physxArticulation:solverPositionIterationCount",
              Sdf.ValueTypeNames.Int, solver.position_iterations)
    set_attr(root_prim, "physxArticulation:solverVelocityIterationCount",
              Sdf.ValueTypeNames.Int, solver.velocity_iterations)
    set_attr(root_prim, "physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float, 0.0)
    set_attr(root_prim, "physxArticulation:stabilizationThreshold", Sdf.ValueTypeNames.Float, 0.0)
    return jpath


def _filter_rest_contacts(stage, segments, link_paths, material, extra=()) -> list:
    """Disable contacts between capsule pairs that already intersect at rest (other than jointed pairs).

    ``extra`` adds link pairs to filter whatever their geometry. These are the two links of a releasable joint: they
    intersect at the joint and are kept apart only by the joint's own contact filter, which ends when the joint is
    released."""
    pairs = list(rest_overlap_pairs(segments, min_radius=material.min_collision_radius_m)) + [tuple(p) for p in extra]
    by_link: dict = {}
    for i, j in pairs:
        by_link.setdefault(i, []).append(j)
    for i, targets in by_link.items():
        prim = stage.GetPrimAtPath(link_paths[i])
        api = UsdPhysics.FilteredPairsAPI.Apply(prim)
        api.CreateFilteredPairsRel().SetTargets([Sdf.Path(link_paths[j]) for j in targets])
    return pairs


def _author_tree_attrs(root_prim, link_paths, tip_paths, source, articulation, material, seg_cfg,
                       segmentation, gravity, statics) -> None:
    """Tree-level bookkeeping attributes on the root prim."""
    set_attr(root_prim, "orchard:linkCount", Sdf.ValueTypeNames.Int, len(link_paths), custom=True)
    set_attr(root_prim, "orchard:tipLinks", Sdf.ValueTypeNames.StringArray,
              [p.rsplit("/", 1)[-1] for p in tip_paths], custom=True)
    set_attr(root_prim, "orchard:treeSource", Sdf.ValueTypeNames.String, str(source), custom=True)
    set_attr(root_prim, "orchard:physicsModel", Sdf.ValueTypeNames.String,
              "capsule_articulation_d6" if articulation else "capsule_chain_d6", custom=True)
    set_attr(root_prim, "orchard:builderVersion", Sdf.ValueTypeNames.Int, BUILDER_VERSION, custom=True)
    set_attr(root_prim, "orchard:material", Sdf.ValueTypeNames.String,
              json.dumps(asdict(material)), custom=True)
    set_attr(root_prim, "orchard:segmentation", Sdf.ValueTypeNames.String,
              json.dumps(asdict(seg_cfg)), custom=True)
    set_attr(root_prim, "orchard:linkBudget", Sdf.ValueTypeNames.Int,
              int(seg_cfg.max_links or 0), custom=True)
    set_attr(root_prim, "orchard:segmentationCoarsened", Sdf.ValueTypeNames.Int,
              int(segmentation.attempts), custom=True)
    set_attr(root_prim, "orchard:foldedOrgans", Sdf.ValueTypeNames.Int,
              int(len(segmentation.folded)), custom=True)
    set_attr(root_prim, "orchard:stiffnessLumping", Sdf.ValueTypeNames.String,
              material.stiffness_model, custom=True)
    set_attr(root_prim, "orchard:massModel", Sdf.ValueTypeNames.String,
              material.mass_model, custom=True)
    set_attr(root_prim, "orchard:gravityCompensation", Sdf.ValueTypeNames.Bool,
              bool(material.gravity_compensation), custom=True)
    set_attr(root_prim, "orchard:gravityMagnitude", Sdf.ValueTypeNames.Float,
              float(gravity), custom=True)
    set_attr(root_prim, "orchard:maxDriveTargetDeg", Sdf.ValueTypeNames.Float,
              float(statics.max_drive_target_deg), custom=True)
    set_attr(root_prim, "orchard:clampedJoints", Sdf.ValueTypeNames.Int, int(statics.clamped_joints), custom=True)
    set_attr(root_prim, "orchard:jointsOverRupture", Sdf.ValueTypeNames.Int, int(statics.over_rupture_joints), custom=True)
    set_attr(root_prim, "orchard:unstableJoints", Sdf.ValueTypeNames.Int, int(statics.unstable_joints), custom=True)
    set_attr(root_prim, "orchard:maxRuptureMargin", Sdf.ValueTypeNames.Float, float(statics.max_rupture_margin), custom=True)
    set_attr(root_prim, "orchard:maxStabilityRatio", Sdf.ValueTypeNames.Float, float(statics.max_stability_ratio), custom=True)
    set_attr(root_prim, "orchard:totalMass", Sdf.ValueTypeNames.Float,
              float(statics.link_mass.sum()), custom=True)
