"""Blow wind through a composed articulated-tree scene (Isaac Sim).

    scripts/run_isaac.sh ltreesim/tools/simulate_wind.py --scene results/dense_row/scene.usd \\
        --wind-speed 12 --wind-dirs 0 90 180 --segment-seconds 4 \\
        --record results/dense_row/wind --metrics-json results/dense_row/wind/metrics.json

Opens a ``scene.usd`` from ``build_articulated_scene.py``, lets it settle without wind, then holds each bearing of
``--wind-dirs`` for ``--segment-seconds``. Every physics step each capsule link gets quadratic drag from the mean wind
plus gusts. Its drag area is the capsule plus the apple area the asset records on it (``orchard:fruitArea``).
Detachable apples get their own drag, and leaves only flutter. Apples fall and, with ``--branch-break``, branches
break. ``--fruit-mass-scale``, ``--fruit-ramp`` and ``--fruit-grow`` scale the apples' mass, bring their weight on
gradually or grow them during the run. Stepping is fixed: one update advances 1/``--fps`` s in
``--physics-hz``/``--fps`` PhysX substeps.

Prints one JSON record after ``[wind] RESULT`` and writes it to ``--metrics-json``: tip displacement (from the authored
pose while settling, from the settled pose under wind), contacts, detached apples, broken branches and stability.
``--record DIR`` saves the frames and ``wind.mp4`` with the sky replaced by a soft gradient. ``--still FILE`` renders
one frame of the settled scene instead of a run. The exit code is 2 when the simulation becomes unstable.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="scene.usd to simulate")
    ap.add_argument("--wind-speed", type=float, default=10.0, help="mean speed [m/s]")
    ap.add_argument("--wind-dirs", type=float, nargs="+", default=[0.0],
                    help="bearings [deg] held in turn (0=+X, 90=+Y)")
    ap.add_argument("--segment-seconds", type=float, default=4.0,
                    help="simulated seconds per direction")
    ap.add_argument("--settle-seconds", type=float, default=2.0,
                    help="windless settle before the first direction (rest-pose hold metric)")
    ap.add_argument("--gust", type=float, default=0.4, help="gust sigma / mean speed")
    ap.add_argument("--gust-tau", type=float, default=1.5, help="gust correlation time [s]")
    ap.add_argument("--cd", type=float, default=1.0, help="drag coefficient of the capsule links")
    ap.add_argument("--fruit-cd", type=float, default=0.5,
                    help="drag coefficient of detachable apples (rigid spheres)")
    ap.add_argument("--fruit-ramp", type=float, default=0.0,
                    help="seconds over which the weight of the apples comes onto the branches (a smooth step), so that the "
                         "load causes no transient: gravity is switched off on the apples and the driver applies their "
                         "weight; 0: the full weight hangs on the tree from the first step")
    ap.add_argument("--fruit-grow", type=float, default=0.0,
                    help="seconds over which the apples grow, in size and in weight (in place of --fruit-ramp): their "
                         "diameter rises by a smooth step from --fruit-grow-from times the diameter they were built with "
                         "to the diameter of --fruit-mass-scale (its cube root), the drawn apple is scaled with it about "
                         "the point its stem hangs from, and its weight goes with its volume (gravity is off on the "
                         "apples and the driver applies the weight; the mass that resists motion is the full-grown one "
                         "throughout, and the collider keeps the built size)")
    ap.add_argument("--fruit-grow-from", type=float, default=0.4,
                    help="with --fruit-grow: the diameter of an apple at the start, as a multiple of the built diameter")
    ap.add_argument("--fruit-grow-apple", action="append", default=[], metavar="NAME=FROM:MASS",
                    help="with --fruit-grow: the apple with this prim name (as fruit_655; repeatable) grows from FROM times "
                         "its built diameter to the diameter of MASS times its built mass, in place of --fruit-grow-from "
                         "and --fruit-mass-scale: an apple that grows at another rate than the rest")
    ap.add_argument("--fruit-mass-scale", type=float, default=1.0,
                    help="multiply the mass and the inertia of every apple by this factor (a heavier or lighter crop on "
                         "the same tree; the apples are drawn at the size they were built with)")
    ap.add_argument("--stem-hold", type=float, default=None,
                    help="seconds the stem force must stay above the retention force before the stem breaks "
                         "(default: the asset's orchard:breakHoldS, 0.1 s)")
    ap.add_argument("--no-stem-monitor", action="store_true",
                    help="leave detachment to PhysX's one-step breakForce alone")
    ap.add_argument("--branch-break", action="store_true",
                    help="break a branch joint whose bending stays at or above its rupture angle for --branch-hold "
                         "seconds: a releasable joint (orchard:releasable) is disabled and the branch beyond it falls; any other "
                         "loses its spring, so the branch hangs from the joint (off by default)")
    ap.add_argument("--branch-hold", type=float, default=0.1,
                    help="seconds the bending must stay at or above the rupture angle before the joint breaks")
    ap.add_argument("--physics-hz", type=int, default=240,
                    help="PhysX rate; overrides the rate authored in the scene")
    ap.add_argument("--fps", type=int, default=30, help="frames per simulated second")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", default=None, help="directory for frames + mp4")
    ap.add_argument("--still", default=None,
                    help="render one frame of the scene after the settle phase to this PNG and stop (no wind)")
    ap.add_argument("--sky-top", type=float, nargs=3, default=None, metavar=("R", "G", "B"),
                    help="sky colour at the top of the frame, sRGB 0-1")
    ap.add_argument("--sky-horizon", type=float, nargs=3, default=None, metavar=("R", "G", "B"),
                    help="sky colour at the horizon, which the far ground blends into, sRGB 0-1")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1000)
    ap.add_argument("--subframes", type=int, default=4)
    ap.add_argument("--metrics-json", default=None)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--hold", action="store_true",
                    help="after the last segment keep Isaac Sim open until the window is closed")
    return ap.parse_args()


args = parse_args()

from isaacsim import SimulationApp  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from argo import gpus  # noqa: E402

simulation_app = SimulationApp(gpus.isaac_config({"headless": bool(args.headless)}))

import math  # noqa: E402

import carb  # noqa: E402
import numpy as np  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics, Vt  # noqa: E402

import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx.bindings._physx import ContactEventType  # noqa: E402

from ltreesim.wind import (  # noqa: E402
    BranchMonitor, GustyWind, StemMonitor, drag_forces, flutter_frames, flutter_pose, flutter_traits, grown_size, joint_bending, load_share, local_points,
    tip_points,
)

EXPLOSION_SPEED = 50.0  # m/s
#: The sky gradient of the saved frames (sRGB, 0-1): the colour at the top of the frame and at the horizon.
SKY_TOP, SKY_HORIZON = (0.985, 0.985, 0.98), (0.87, 0.90, 0.85)
#: Distances from the camera [m] between which the scene fades into the sky colour, so no horizon line shows.
FADE_START_M, FADE_END_M = 10.0, 40.0
REST_DRIFT_WARN_M = 0.03  # tip drift after the windless settle [m] above which a warning is printed


#: ``manual`` is set by ``simulation_view`` when it has to attach PhysX to the stage for the tensor API. The timeline
#: then does not step it, so the driver steps PhysX itself (``simulate`` + ``fetch_results`` per substep) and
#: ``update()`` only renders.
PHYSICS = {"manual": False}


def quat_matrix(q) -> "np.ndarray":
    """The rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = [float(c) for c in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def grown_apple_matrix(position, quat, g: dict, k: float):
    """The world transform of the drawn apple ``g`` (its placement ``t0``, ``R0``, ``s0`` under its body and the
    ``pivot`` it is scaled about, all in the body's frame) at ``k`` times its built size, for a body at ``position``
    with the orientation ``quat`` (x, y, z, w)."""
    M = np.eye(4)
    M[:3, :3] = quat_matrix(quat) @ g["R0"] @ np.diag(k * g["s0"])
    M[:3, 3] = np.asarray(position, dtype=float) + quat_matrix(quat) @ (g["pivot"] + k * (g["t0"] - g["pivot"]))
    return Gf.Matrix4d(*[float(c) for c in M.T.reshape(-1)])   # USD matrices act on row vectors


def simulation_view(backend: str = "numpy"):
    """``omni.physics.tensors.create_simulation_view``, attaching PhysX to the open stage first when Isaac needs it
    (the view otherwise fails with "no valid attached USD stage id"). Sets ``PHYSICS["manual"]`` in that case."""
    import omni.physics.tensors as tensors
    import omni.physx
    import omni.usd
    try:
        return tensors.create_simulation_view(backend)
    except Exception:  # noqa: BLE001
        omni.physx.get_physx_simulation_interface().attach_stage(omni.usd.get_context().get_stage_id())
        simulation_app.update()
        view = tensors.create_simulation_view(backend)
        PHYSICS["manual"] = True
        print("[wind] PhysX attached to the stage for the tensor API; the driver steps physics itself", flush=True)
        return view


def link_attr(prim, name, default):
    attr = prim.GetAttribute(name)
    value = attr.Get() if attr else None
    return default if value is None else float(value)


def set_physics_rate(stage, hz: int) -> int:
    """Author ``physxScene:timeStepsPerSecond`` on every physics scene and return the count."""
    n = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            attr = prim.GetAttribute("physxScene:timeStepsPerSecond")
            if not attr:
                attr = prim.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt)
            attr.Set(int(hz))
            n += 1
    return n


def main() -> int:
    scene_path = Path(args.scene).resolve()
    if not scene_path.is_file():
        raise SystemExit(f"scene not found: {scene_path}")

    ctx = omni.usd.get_context()
    ctx.open_stage(str(scene_path))
    stage = ctx.get_stage()

    # Fixed stepping: one update() is 1/fps s of simulated time in hz/fps PhysX substeps, recording or not.
    fps = max(1, args.fps)
    stage.SetTimeCodesPerSecond(fps)
    n_scenes = set_physics_rate(stage, args.physics_hz)
    settings = carb.settings.get_settings()
    settings.set_bool("/app/player/useFixedTimeStepping", True)
    settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
    settings.set_int("/app/runLoops/main/rateLimitFrequency", fps)
    settings.set_int("/persistent/simulation/minFrameRate", fps)

    # The links of every tree: capsule size, apple drag area and, before physics runs, the authored tip positions.
    trees: dict = {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "/links/L" in path and prim.GetTypeName() == "Xform":
            trees.setdefault(path.split("/links/")[0], []).append(path)
    if not trees:
        raise SystemExit(f"no articulated tree links found in {scene_path}")
    radii, lengths, is_tip, organ_area, authored_tip = {}, {}, {}, {}, {}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for paths in trees.values():
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            radii[path] = link_attr(prim, "orchard:segmentRadius", 0.005)
            lengths[path] = link_attr(prim, "orchard:segmentLength", 0.1)
            tip = prim.GetAttribute("orchard:isTip")
            is_tip[path] = bool(tip.Get()) if tip else False
            organ_area[path] = link_attr(prim, "orchard:fruitArea", 0.0)
            if is_tip[path]:
                end = cache.GetLocalToWorldTransform(prim).Transform(
                    Gf.Vec3d(0.5 * lengths[path], 0.0, 0.0))
                authored_tip[path] = np.array([end[0], end[1], end[2]])
    builder_versions = sorted({
        int(link_attr(stage.GetPrimAtPath(t), "orchard:builderVersion", 1)) for t in trees})
    total_organ_area = float(sum(organ_area.values()))
    # Detachable apples: rigid spheres hung on stem joints (they carry orchard:stemJoint).
    apples: dict = {}
    for prim in stage.Traverse():
        if prim.GetAttribute("orchard:stemJoint") and prim.GetTypeName() == "Sphere":
            path = str(prim.GetPath())
            tree_prefix = path.split("/fruits/")[0]
            link_name = str(prim.GetAttribute("orchard:attachLink").Get()).rsplit("/", 1)[-1]
            joint_name = str(prim.GetAttribute("orchard:stemJoint").Get()).rsplit("/", 1)[-1]
            joint_path = f"{tree_prefix}/joints/fruits/{joint_name}"
            joint_prim = stage.GetPrimAtPath(joint_path)
            apples[path] = {
                "link": f"{tree_prefix}/links/{link_name}",
                "attach_local": np.array(prim.GetAttribute("orchard:attachLocal").Get(), dtype=float),
                "stem": link_attr(prim, "orchard:stemLength", 0.06),
                "radius": link_attr(prim, "orchard:fruitRadius", 0.03),
                "joint": joint_path if joint_prim else None,
                "break_force": link_attr(joint_prim, "physics:breakForce", float("inf")) if joint_prim else float("inf"),
                # NaN without a retention force on the joint: such a stem breaks by PhysX's breakForce only.
                "retention": link_attr(joint_prim, "orchard:retentionForce", float("nan")) if joint_prim else float("nan"),
                "hold_s": link_attr(joint_prim, "orchard:breakHoldS", 0.1) if joint_prim else 0.1,
            }
    print(f"[wind] {len(trees)} tree(s), {len(radii)} links, builder v{builder_versions}, "
          f"organ drag area {total_organ_area:.2f} m^2, {len(apples)} detachable apple(s), "
          f"{n_scenes} physics scene(s) at {args.physics_hz} Hz, {fps} fps, scene {scene_path}",
          flush=True)

    # The render product must exist before the timeline starts.
    annot = frame_dir = None
    if args.record or args.still:
        import omni.replicator.core as rep

        # The sky renders with zero alpha and is composited in ``save_frame``. Screen-space ambient
        # occlusion is off because it darkens the open ground unevenly.
        settings.set_bool("/rtx/post/backgroundZeroAlpha/enabled", True)
        settings.set_bool("/rtx/ambientOcclusion/enabled", False)
        if args.record:
            frame_dir = Path(args.record) / "frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
        camera = "/World/Camera" if stage.GetPrimAtPath("/World/Camera") else None
        rep.orchestrator.set_capture_on_play(False)
        rp = (rep.create.render_product(camera, (args.width, args.height))
              if camera else rep.create.render_product(
                  rep.create.camera(position=(0, -12, 3), rotation=(80, 0, 0)),
                  (args.width, args.height)))
        annot = rep.AnnotatorRegistry.get_annotator("rgb")
        annot.attach(rp)
        depth_annot = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
        depth_annot.attach(rp)

    if args.fruit_grow > 0.0 and args.fruit_ramp > 0.0:
        raise SystemExit("--fruit-grow and --fruit-ramp both set the apples' weight over time; give one of them")
    if args.fruit_mass_scale <= 0.0:
        raise SystemExit("--fruit-mass-scale must be positive")
    # --fruit-grow-apple: apple name -> (start diameter, full-grown mass), each over the built one.
    grow_own: dict = {}
    for item in args.fruit_grow_apple:
        try:
            name, values = item.split("=")
            grow_own[name] = tuple(float(v) for v in values.split(":"))
            assert len(grow_own[name]) == 2
        except (ValueError, AssertionError):
            raise SystemExit(f"--fruit-grow-apple takes NAME=FROM:MASS, got {item!r}")
    if grow_own and args.fruit_grow <= 0.0:
        raise SystemExit("--fruit-grow-apple needs --fruit-grow")
    unknown = sorted(set(grow_own) - {path.rsplit("/", 1)[-1] for path in apples})
    if unknown:
        raise SystemExit(f"--fruit-grow-apple: no apple named {unknown}")

    def growth_of(path) -> tuple:
        """(start diameter, full-grown diameter, full-grown mass), each over the built one, of the apple at ``path``."""
        start, mass = grow_own.get(path.rsplit("/", 1)[-1], (args.fruit_grow_from, args.fruit_mass_scale))
        return start, mass ** (1.0 / 3.0), mass

    if args.fruit_grow > 0.0:
        for path in apples:
            start, grown, mass = growth_of(path)
            if not (mass > 0.0 and 0.0 < start <= grown):
                raise SystemExit(f"{path.rsplit('/', 1)[-1]}: the start diameter must be positive and at most the full-grown one "
                                 f"(the cube root of the mass scale), got {start:g} and {grown:.3f}")
    if args.fruit_ramp > 0.0 or args.fruit_grow > 0.0:
        # The driver applies the apples' weight itself (``fruit_weight``), so PhysX's gravity is switched off on them
        # before anything is stepped (Isaac already steps while the views are made). In memory only: the scene file is
        # not saved.
        for path in apples:
            stage.GetPrimAtPath(path).CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)

    # --fruit-grow draws every apple at its current size. The apple under its rigid body is hidden, and a copy outside
    # the tree is posed before every render at the body's pose and scaled about the point the stem hangs from (the stem
    # joint's anchor in the apple's frame). An apple drawn as the collider sphere itself (no apple asset) keeps its
    # size. In memory only, as above.
    grown_apples: dict = {}
    if args.fruit_grow > 0.0:
        for path, a in apples.items():
            child = stage.GetPrimAtPath(f"{path}/apple")
            joint = stage.GetPrimAtPath(a["joint"]) if a["joint"] else None
            if not child or not joint:
                continue
            ops = {op.GetOpName(): op.Get() for op in UsdGeom.Xformable(child).GetOrderedXformOps()}
            if set(ops) != {"xformOp:translate", "xformOp:orient", "xformOp:scale"}:
                continue
            copy = stage.DefinePrim(f"/GrownApples/{path.rsplit('/', 1)[-1]}_{len(grown_apples)}", "Xform")
            copy.GetReferences().AddInternalReference(child.GetPath())
            UsdGeom.Imageable(child).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            UsdGeom.Imageable(copy).CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited)
            xf = UsdGeom.Xformable(copy)
            xf.ClearXformOpOrder()
            q0 = ops["xformOp:orient"]
            g = {"op": xf.AddTransformOp(), "t0": np.array(ops["xformOp:translate"], dtype=float),
                 "R0": quat_matrix([*q0.GetImaginary(), q0.GetReal()]), "s0": np.array(ops["xformOp:scale"], dtype=float),
                 "pivot": np.array(UsdPhysics.Joint(joint).GetLocalPos1Attr().Get(), dtype=float)}
            M = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            rot = M.ExtractRotationQuat()
            g["op"].Set(grown_apple_matrix(np.array(M.ExtractTranslation()), [*rot.GetImaginary(), rot.GetReal()], g, growth_of(path)[0]))
            grown_apples[path] = g
        print(f"[wind] apples grow over {args.fruit_grow:g} s from {args.fruit_grow_from:g} to {args.fruit_mass_scale ** (1.0 / 3.0):.3f} times "
              f"the built diameter; {len(grown_apples)} of {len(apples)} are drawn at their size"
              + "".join(f"; {name} from {a:g} to {m ** (1.0 / 3.0):.3f}" for name, (a, m) in sorted(grow_own.items())), flush=True)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    simulation_app.update()

    sim_view = simulation_view("numpy")
    view = sim_view.create_rigid_body_view("/World/Trees/*/links/*")
    paths = list(view.prim_paths)
    radii_a = np.array([radii.get(p, 0.005) for p in paths])
    lengths_a = np.array([lengths.get(p, 0.1) for p in paths])
    tip_mask = np.array([is_tip.get(p, False) for p in paths])
    tip_idx = np.where(tip_mask)[0]
    extra_area = np.array([organ_area.get(p, 0.0) for p in paths])
    masses = np.asarray(view.get_masses(), dtype=float).reshape(-1)
    all_idx = np.arange(len(paths), dtype=np.uint32)
    tree_of_link = {p: p.split("/links/")[0] for p in paths}
    rest_authored = (np.array([authored_tip[paths[i]] for i in tip_idx])
                     if len(tip_idx) else np.zeros((0, 3)))
    link_index = {p: i for i, p in enumerate(paths)}

    # Kinematic leaf flutter: pieces with orchard:flutter* metadata are posed each frame from time and the local wind
    # speed (three axes about the petiole hinge). Leaves are never physics bodies.
    flutter_rng = np.random.default_rng(args.seed + 424242)
    flutter_pieces = []
    for prim in stage.Traverse():
        if prim.GetName() != "leaves" or not prim.GetAttribute("orchard:flutterHinge"):
            continue
        link_path = str(prim.GetPath().GetParentPath())
        if link_path not in link_index:
            continue
        mesh = UsdGeom.Mesh(prim)
        rest = np.asarray(mesh.GetPointsAttr().Get(), dtype=float).reshape(-1, 3)
        hinge = np.asarray(prim.GetAttribute("orchard:flutterHinge").Get(), dtype=float).reshape(-1, 3)
        axis = np.asarray(prim.GetAttribute("orchard:flutterAxis").Get(), dtype=float).reshape(-1, 3)
        vert_leaf = np.asarray(prim.GetAttribute("orchard:flutterLeaf").Get(), dtype=int)
        freq, phases = flutter_traits(len(hinge), int(flutter_rng.integers(1 << 31)))
        flutter_pieces.append({"attr": mesh.GetPointsAttr(), "rest": rest, "hinge": hinge, "vl": vert_leaf,
                               "axes": flutter_frames(rest, hinge, axis, vert_leaf),
                               "freq": freq, "phases": phases, "link": link_index[link_path]})
    if flutter_pieces:
        print(f"[wind] leaf flutter: {len(flutter_pieces)} pieces, "
              f"{sum(len(p['hinge']) for p in flutter_pieces)} leaves", flush=True)

    def update_flutter(t, velocities):
        rel = np.linalg.norm(state["v"][None, :] - velocities[:, :3], axis=1)
        for piece in flutter_pieces:
            speed = np.full(len(piece["hinge"]), rel[piece["link"]])
            posed = flutter_pose(t, speed, piece["rest"], piece["hinge"], piece["axes"], piece["vl"],
                                    piece["freq"], piece["phases"])
            piece["attr"].Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(posed.astype(np.float32))))

    fruit_view = None
    if apples:
        fruit_view = sim_view.create_rigid_body_view("/World/Trees/*/fruits/*")
        f_paths = list(fruit_view.prim_paths)
        f_link = np.array([link_index.get(apples[p]["link"], 0) for p in f_paths])
        f_attach = np.array([apples[p]["attach_local"] for p in f_paths])
        f_stem = np.array([apples[p]["stem"] for p in f_paths])
        f_area = np.array([math.pi * apples[p]["radius"] ** 2 for p in f_paths])
        f_zero = np.zeros(len(f_paths))
        f_from, f_grown, f_scale = (np.array(v, dtype=float) for v in zip(*[growth_of(p) for p in f_paths]))
        if np.any(f_scale != 1.0):
            fruit_view.set_masses((np.asarray(fruit_view.get_masses(), dtype=np.float32).reshape(len(f_paths), -1) * f_scale[:, None]).astype(np.float32),
                                  np.arange(len(f_paths), dtype=np.uint32))
            fruit_view.set_inertias((np.asarray(fruit_view.get_inertias(), dtype=np.float32).reshape(len(f_paths), -1) * f_scale[:, None]).astype(np.float32),
                                    np.arange(len(f_paths), dtype=np.uint32))
        f_masses = np.asarray(fruit_view.get_masses(), dtype=float).reshape(-1)
        f_idx = np.arange(len(f_paths), dtype=np.uint32)
        missing = sum(1 for p in f_paths if apples[p]["link"] not in link_index)
        if missing:
            print(f"[wind] WARNING: {missing} apple(s) reference links outside the view", flush=True)
    # Stems break two ways. The driver disables a stem whose force stays above the retention force for the hold time
    # (StemMonitor, from the apple's own dynamics, so a one-step spike does not shed fruit). PhysX breaks it at its
    # one-step breakForce, a multiple of the retention force. Detachment is measured geometrically either way.
    stems = {"first_detach_t": None, "pending": [], "broken_by_hold": 0, "broken_log": [], "monitor": None, "f_prev": None}
    if fruit_view is not None and not args.no_stem_monitor:
        retention = np.array([apples[p]["retention"] for p in f_paths])
        has = np.isfinite(retention)
        if has.any():
            scene_g = 9.81
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.Scene):
                    scene_g = float(UsdPhysics.Scene(prim).GetGravityMagnitudeAttr().Get() or scene_g)
                    break
            hold = np.array([apples[p]["hold_s"] for p in f_paths]) if args.stem_hold is None else np.full(len(f_paths), args.stem_hold)
            # Apples without a retention force never break through the monitor.
            retention = np.where(has, retention, np.inf)
            stems["monitor"] = StemMonitor(f_masses, retention, hold, gravity=(0.0, 0.0, -scene_g))
            stems["joints"] = [apples[p]["joint"] for p in f_paths]
            print(f"[wind] stem monitor: {int(has.sum())} apple(s), retention {np.unique(retention[has]).round(2).tolist()} N "
                  f"held {np.unique(hold).round(3).tolist()} s; PhysX breakForce "
                  f"{sorted({round(apples[p]['break_force'], 2) for p in f_paths})} N", flush=True)
        else:
            print("[wind] stem monitor off: the assets carry no orchard:retentionForce; PhysX breakForce only", flush=True)

    def break_pending():
        """Release the stems the monitor condemned during the last physics steps (USD edits outside the step callback)."""
        n = 0
        while stems["pending"]:
            i = stems["pending"].pop()
            jp = stems["joints"][i]
            jprim = stage.GetPrimAtPath(jp) if jp else None
            if jprim and jprim.IsValid():
                UsdPhysics.Joint(jprim).GetJointEnabledAttr().Set(False)
                stems["broken_log"].append((i, state["t"]))
                n += 1
        stems["broken_by_hold"] += n
        return n

    # With --branch-break a joint breaks when its bending has stayed at or above its rupture angle for the hold time
    # (BranchMonitor). A releasable joint (``orchard:releasable``, kept out of the articulation by the builder) is
    # disabled and the branch falls. PhysX cannot take any other joint out of an articulation at run time, so the
    # driver sets its spring to zero and the branch hangs from the joint.
    branches = {"trees": [], "pending": [], "broken": [], "first_break_t": None, "ready": not args.branch_break,
                "releasable": None, "pending_release": []}

    def monitored(art) -> dict:
        """One articulation's joints with their rupture angles and a monitor on them."""
        joints, joint_of_dof = [], []
        for dp in art.dof_paths[0]:
            jp = dp if stage.GetPrimAtPath(dp).IsValid() else re.sub(r"[:_]\d+$", "", dp)     # a multi-DOF joint: its path and the DOF index
            if jp not in joints:
                joints.append(jp)
            joint_of_dof.append(joints.index(jp))
        rupture = []
        for jp in joints:
            a = stage.GetPrimAtPath(jp).GetAttribute("orchard:ruptureAngleDeg") if stage.GetPrimAtPath(jp).IsValid() else None
            v = a.Get() if a else None
            rupture.append(math.radians(float(v)) if v else float("inf"))       # no angle authored: never breaks
        return {"view": art, "joints": joints, "joint_of_dof": np.array(joint_of_dof, dtype=int),
                "monitor": BranchMonitor(joint_of_dof, rupture, hold_s=args.branch_hold)}

    def watch_branches():
        """One monitor per tree. An articulation view can only be made after the first physics step, when PhysX holds
        the articulation, so this runs then."""
        branches["ready"] = True
        trees_root = stage.GetPrimAtPath("/World/Trees")
        for tree_prim in (trees_root.GetChildren() if trees_root and trees_root.IsValid() else []):
            # The view is addressed by the tree prim (the articulation root) or, where PhysX moved the root onto the
            # first link of a fixed-base tree, by that link.
            patterns = [str(tree_prim.GetPath())]
            for jp_ in Usd.PrimRange(tree_prim):
                if jp_.IsA(UsdPhysics.FixedJoint):
                    patterns += [str(t) for t in UsdPhysics.Joint(jp_).GetBody1Rel().GetTargets()]
            art = None
            for pattern in patterns:
                try:
                    cand = sim_view.create_articulation_view(pattern)
                    if cand is not None and cand.count == 1:
                        art = cand
                        break
                except Exception:       # no articulation under this pattern
                    continue
            if art is None:
                print(f"[wind] WARNING: no articulation view for {tree_prim.GetPath()}: its branches are not monitored", flush=True)
                continue
            branches["trees"].append(monitored(art))
        watch_releasable(trees_root)
        n_j = sum(len(t["joints"]) for t in branches["trees"])
        n_r = sum(int(t["monitor"].can_break.sum()) for t in branches["trees"])
        print(f"[wind] branch monitor: {len(branches['trees'])} articulation(s), {n_j} joint(s), {n_r} with a rupture angle, "
              f"held {args.branch_hold:.3f} s", flush=True)

    def watch_releasable(trees_root):
        """The releasable joints of every tree: no articulation reports their position, so their bending is read off
        the two links they join (``joint_bending``). The branch beyond each is an articulation of its own, whose
        joints are monitored like the tree's."""
        def xyzw(q):
            return [*q.GetImaginary(), q.GetReal()]
        found = {"joints": [], "parent": [], "child": [], "rot0": [], "rot1": [], "targets": [], "rupture": []}
        for jprim in (Usd.PrimRange(trees_root) if trees_root and trees_root.IsValid() else []):
            flag = jprim.GetAttribute("orchard:releasable")
            if not (jprim.IsA(UsdPhysics.Joint) and flag and flag.Get()):
                continue
            joint = UsdPhysics.Joint(jprim)
            b0, b1 = [str(t) for t in joint.GetBody0Rel().GetTargets()], [str(t) for t in joint.GetBody1Rel().GetTargets()]
            angle = jprim.GetAttribute("orchard:ruptureAngleDeg").Get() if jprim.GetAttribute("orchard:ruptureAngleDeg") else None
            if not (b0 and b1 and b0[0] in link_index and b1[0] in link_index and angle):
                print(f"[wind] WARNING: releasable joint {jprim.GetPath()} has no links in view or no rupture angle: not monitored", flush=True)
                continue
            found["joints"].append(str(jprim.GetPath()))
            found["parent"].append(link_index[b0[0]]); found["child"].append(link_index[b1[0]])
            found["rot0"].append(xyzw(joint.GetLocalRot0Attr().Get())); found["rot1"].append(xyzw(joint.GetLocalRot1Attr().Get()))
            found["targets"] += [math.radians(float(UsdPhysics.DriveAPI(jprim, axis).GetTargetPositionAttr().Get() or 0.0)) for axis in ("rotY", "rotZ")]
            found["rupture"].append(math.radians(float(angle)))
            try:                        # the branch beyond: its own articulation, rooted at the joint's child link
                art = sim_view.create_articulation_view(b1[0])
            except Exception:
                art = None
            if art is not None and art.count == 1:      # a branch of one link has no joint of its own
                branches["trees"].append(monitored(art))
        if found["joints"]:
            n = len(found["joints"])
            branches["releasable"] = {
                "joints": found["joints"], "parent": np.array(found["parent"]), "child": np.array(found["child"]),
                "rot0": np.array(found["rot0"], dtype=float), "rot1": np.array(found["rot1"], dtype=float),
                "targets": np.array(found["targets"], dtype=float),
                "monitor": BranchMonitor(np.repeat(np.arange(n), 2), found["rupture"], hold_s=args.branch_hold)}
            print(f"[wind] branch monitor: {n} releasable joint(s): {found['joints']}", flush=True)

    def break_branches():
        """Break the joints the monitors condemned during the last physics steps. A releasable joint is disabled (USD
        edit outside the step callback) and any other loses its spring."""
        while branches["pending_release"]:
            jp = branches["releasable"]["joints"][branches["pending_release"].pop()]
            jprim = stage.GetPrimAtPath(jp)
            if jprim and jprim.IsValid():
                UsdPhysics.Joint(jprim).GetJointEnabledAttr().Set(False)
                branches["broken"].append({"joint": jp, "t": round(state["t"], 3), "released": True})
                print(f"[wind] branch broke off at t={state['t']:.3f} s: {jp}", flush=True)
        while branches["pending"]:
            tr, new = branches["pending"].pop()
            k = np.asarray(tr["view"].get_dof_stiffnesses(), dtype=np.float32).copy()
            k[0, np.isin(tr["joint_of_dof"], new)] = 0.0
            tr["view"].set_dof_stiffnesses(k, np.zeros(1, dtype=np.uint32))
            for j in new:
                branches["broken"].append({"joint": tr["joints"][int(j)], "t": round(state["t"], 3), "released": False})
                print(f"[wind] branch broke at t={state['t']:.3f} s: {tr['joints'][int(j)]}", flush=True)
        if branches["broken"] and branches["first_break_t"] is None:
            branches["first_break_t"] = min(b["t"] for b in branches["broken"])

    def branch_peak():
        """The largest bending over the rupture angle that any monitored joint reached, or None without a monitor."""
        peaks = [t["monitor"].peak for t in branches["trees"]] + ([branches["releasable"]["monitor"].peak] if branches["releasable"] else [])
        peaks = [float(p.max()) for p in peaks if len(p)]
        return round(max(peaks), 3) if peaks else None

    def apples_detached(T):
        """The number of apples farther than 3 stem lengths from their attachment point."""
        if fruit_view is None:
            return 0
        attach = local_points(T[f_link], f_attach)
        dist = np.linalg.norm(fruit_view.get_transforms()[:, :3] - attach, axis=1)
        n = int(np.sum(dist > 3.0 * f_stem))
        if n and stems["first_detach_t"] is None:
            stems["first_detach_t"] = state["t"]
        return n

    rng = np.random.default_rng(args.seed)
    wind = GustyWind(args.wind_speed, args.wind_dirs[0], args.gust,
                     args.gust_tau, rng)
    state = {"t": 0.0, "steps": 0, "v": np.zeros(3), "on": False}
    ramp = {"on": fruit_view is not None and (args.fruit_ramp > 0.0 or args.fruit_grow > 0.0), "g": 9.81}
    if ramp["on"]:
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                ramp["g"] = float(UsdPhysics.Scene(prim).GetGravityMagnitudeAttr().Get() or ramp["g"])
                break

    def fruit_weight(t):
        """With ``--fruit-ramp`` or ``--fruit-grow``: the weight [N, 3] that the driver applies at each apple's centre at
        time t (gravity is off on the apples). It is the share of the full weight that the ramp has put on or that the
        apple has grown to. The second value is what the stem monitor must take as applied, since it reckons with
        gravity on the apple: the weight that is not on yet, as a force upwards. (None, None) without either."""
        if not ramp["on"]:
            return None, None
        share = (grown_size(t, args.fruit_grow, f_from, f_grown) / f_grown) ** 3 if args.fruit_grow > 0.0 else load_share(t, args.fruit_ramp, floor=0.0)
        W = np.zeros((len(f_masses), 3))
        W[:, 2] = -f_masses * ramp["g"] * share
        missing = np.zeros_like(W)
        missing[:, 2] = f_masses * ramp["g"] * (1.0 - share)
        return W, missing

    def draw_growth(t):
        """The drawn apples at their size of time t, at the poses the bodies have now (USD edits: call outside the step
        callback, after the physics of a frame and before its render)."""
        if not grown_apples or fruit_view is None:
            return
        k = grown_size(t, args.fruit_grow, f_from, f_grown)
        T = np.asarray(fruit_view.get_transforms(), dtype=float)
        for i, path in enumerate(f_paths):
            g = grown_apples.get(path)
            if g is not None:
                g["op"].Set(grown_apple_matrix(T[i, :3], T[i, 3:7], g, float(k[i])))

    def apply_fruit_force(F, seen_by_monitor):
        """One call per step for all that the driver applies to the apples. The stem monitor is told what it was."""
        if F is None:
            return
        fruit_view.apply_forces_and_torques_at_position(F.astype(np.float32), None, None, f_idx, True)
        stems["f_prev"] = seen_by_monitor

    def on_step(dt):
        state["t"] += dt
        state["steps"] += 1
        monitor = stems["monitor"]
        if monitor is not None:
            # The velocities now carry the previous step's integration, in which the drag applied then acted.
            new = monitor.update(fruit_view.get_velocities(), dt, applied=stems["f_prev"])
            if len(new):
                stems["pending"].extend(int(i) for i in new)
            stems["f_prev"] = None
        for tr in branches["trees"]:
            new = tr["monitor"].update(np.asarray(tr["view"].get_dof_positions())[0], np.asarray(tr["view"].get_dof_position_targets())[0], dt)
            if len(new):
                branches["pending"].append((tr, new))
        rel = branches["releasable"]
        if rel is not None:
            T_links = view.get_transforms()
            new = rel["monitor"].update(joint_bending(T_links[rel["parent"]], T_links[rel["child"]], rel["rot0"], rel["rot1"]).reshape(-1),
                                        rel["targets"], dt)
            branches["pending_release"].extend(int(j) for j in new)
        weight, missing = fruit_weight(state["t"])
        if not state["on"]:
            apply_fruit_force(weight, missing)
            return
        v_wind = wind.step(dt)
        state["v"] = v_wind
        T = view.get_transforms()
        V = view.get_velocities()
        F = drag_forces(T, V, radii_a, lengths_a, extra_area, v_wind, args.cd,
                        masses=masses, dt=dt)
        view.apply_forces_and_torques_at_position(
            F.astype(np.float32), None, None, all_idx, True)
        if fruit_view is not None:
            # Spheres: projected area pi r^2 whatever the orientation.
            Ff = drag_forces(fruit_view.get_transforms(), fruit_view.get_velocities(),
                             f_zero, f_zero, f_area, v_wind, args.fruit_cd,
                             masses=f_masses, dt=dt)
            apply_fruit_force(Ff if weight is None else Ff + weight, Ff if weight is None else Ff + missing)

    physx = omni.physx.get_physx_interface()
    step_sub = physx.subscribe_physics_step_events(on_step)
    physx_sim = omni.physx.get_physx_simulation_interface()
    substeps = max(1, int(round(args.physics_hz / fps)))

    def manual_substeps():
        """The physics of one update, when the timeline does not step it (``PHYSICS["manual"]``)."""
        if not PHYSICS["manual"]:
            return
        dt_phys = 1.0 / args.physics_hz
        for _ in range(substeps):
            physx_sim.simulate(dt_phys, state["t"])
            physx_sim.fetch_results()

    contacts = {"intra": 0, "inter": 0, "ground": 0, "other": 0,
                "max_impulse": 0.0, "min_separation": 0.0, "pairs": set()}

    sky_mode = {"how": None}

    def save_frame(path) -> bool:
        """The annotator's current frame as a PNG with the sky replaced by the soft gradient. The sky is found through
        the frame's alpha when the renderer zeroes it, else as every pixel with no depth (nothing hit). Returns False
        without a frame."""
        data = annot.get_data()
        arr = np.asarray(data) if data is not None else None
        if arr is None or arr.ndim != 3:
            return False
        rgb = arr[:, :, :3].astype(np.float32)
        depth = np.asarray(depth_annot.get_data(), dtype=np.float32).reshape(rgb.shape[0], rgb.shape[1])
        empty = ~np.isfinite(depth) | (depth <= 0.0) | (depth > 1e6)
        # The gradient runs from the top of the frame to the horizon (the first row with ground in the
        # middle column) and stays at the horizon colour below it.
        ground_rows = np.where(~empty[:, rgb.shape[1] // 2])[0]
        horizon = int(ground_rows[0]) if len(ground_rows) else rgb.shape[0] - 1
        rows = np.clip(np.arange(rgb.shape[0]) / max(horizon, 1), 0.0, 1.0)[:, None, None]
        top, bottom = np.array(args.sky_top or SKY_TOP), np.array(args.sky_horizon or SKY_HORIZON)
        sky = np.broadcast_to(255.0 * ((1.0 - rows) * top + rows * bottom), rgb.shape)
        if arr.shape[2] == 4 and arr[:, :, 3].min() < 255:
            alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
            rgb = rgb * alpha + sky * (1.0 - alpha)
            how = "alpha"
        else:
            rgb = np.where(empty[:, :, None], sky, rgb)
            how = "depth mask"
        # Aerial perspective: the far ground blends into the horizon colour, so there is no horizon line.
        fade = np.clip((np.nan_to_num(depth, nan=0.0, posinf=0.0) - FADE_START_M) / (FADE_END_M - FADE_START_M),
                       0.0, 1.0)[:, :, None]
        rgb = rgb * (1.0 - fade) + sky * fade
        if sky_mode["how"] != how:
            sky_mode["how"] = how
            print(f"[wind] sky composited by {how}", flush=True)
        import imageio.v2 as iio
        path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(str(path), rgb.round().astype(np.uint8))
        return True

    def on_contact(headers, data, *_):
        try:
            for h in headers:
                if h.type != ContactEventType.CONTACT_FOUND:
                    continue
                a = str(PhysicsSchemaTools.intToSdfPath(h.actor0))
                b = str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                ta, tb = tree_of_link.get(a), tree_of_link.get(b)
                if ta is None or tb is None:
                    kind = "ground" if "Ground" in a or "Ground" in b else "other"
                elif ta == tb:
                    kind = "intra"
                else:
                    kind = "inter"
                    contacts["pairs"].add(tuple(sorted((ta.split("/")[-1],
                                                        tb.split("/")[-1]))))
                contacts[kind] += 1
                for k in range(h.contact_data_offset,
                               h.contact_data_offset + h.num_contact_data):
                    c = data[k]
                    imp = c.impulse
                    mag = math.sqrt(imp[0] ** 2 + imp[1] ** 2 + imp[2] ** 2)
                    contacts["max_impulse"] = max(contacts["max_impulse"], mag)
                    contacts["min_separation"] = min(contacts["min_separation"],
                                                     float(c.separation))
        except Exception as exc:  # noqa: BLE001
            contacts["errors"] = contacts.get("errors", 0) + 1
            if contacts["errors"] <= 3:
                print(f"[wind] contact callback error: {exc!r}", flush=True)

    contact_sub = omni.physx.get_physx_simulation_interface(
    ).subscribe_contact_report_events(on_contact)

    segments = []
    phases = [("settle", None, args.settle_seconds)] + ([] if args.still else [
        ("wind", d, args.segment_seconds) for d in args.wind_dirs])
    frame_index = 0
    updates = 0
    dt_update = None  # measured sim seconds per simulation_app.update()
    stable = True
    tip_settled = rest_authored.copy()
    tip_tree = [tree_of_link[paths[i]].split("/")[-1] for i in tip_idx]
    hold = {"settle_max": 0.0, "final_max": None, "final_mean": None, "per_tree": {}}
    wall0 = time.time()

    # Phase lengths follow the physics clock (state["t"], accumulated in the step callback), never the update count.
    for name, direction, seconds in phases:
        if seconds <= 0:
            continue
        state["on"] = direction is not None
        if direction is not None:
            wind.set_direction(direction)
        seg = {"phase": name, "direction_deg": direction,
               "seconds": seconds, "sim_seconds": None, "physics_steps": 0, "frames": 0,
               "tip_max_m": 0.0, "tip_mean_m": 0.0,
               "contacts_gained": dict(intra=0, inter=0, ground=0),
               "wind_peak_ms": 0.0, "apples_detached": 0}
        before = {k: contacts[k] for k in ("intra", "inter", "ground")}
        t_start, steps_start = state["t"], state["steps"]
        acc, n = 0.0, 0
        stalled = 0
        while True:
            t_before, steps_before = state["t"], state["steps"]
            manual_substeps()
            # With the driver stepping the physics (above), the bodies are where the coming render shows them. When
            # the timeline steps it inside the update, the drawn apples trail their bodies by one update.
            draw_growth(state["t"])
            if args.record:
                # The orchestrator step advances the app one frame (physics included), renders and pauses the
                # timeline. It is the update in record mode, so every frame is captured once.
                rep.orchestrator.step(rt_subframes=args.subframes, pause_timeline=True)
                if save_frame(frame_dir / f"f_{frame_index:05d}.png"):
                    frame_index += 1
                    seg["frames"] += 1
                if not timeline.is_playing():
                    timeline.play()
            else:
                simulation_app.update()
            updates += 1
            if state["steps"] == steps_before:
                stalled += 1
                if stalled > 200:
                    raise RuntimeError("physics is not advancing (timeline paused?) - "
                                       "200 updates without a physics step")
                continue
            stalled = 0
            if stems["pending"]:
                break_pending()
            if not branches["ready"]:
                watch_branches()
            if branches["pending"] or branches["pending_release"]:
                break_branches()
            if dt_update is None:
                dt_update = state["t"] - t_before
                print(f"[wind] one update() advances {dt_update * 1e3:.2f} ms of sim time "
                      f"({state['steps'] - steps_before} physics steps)", flush=True)
            last = state["t"] - t_start >= seconds - 1e-6

            T = view.get_transforms()
            if np.isnan(T).any():
                stable = False
                break
            ends = tip_points(T[tip_idx], lengths_a[tip_idx]) if len(tip_idx) else np.zeros((0, 3))
            if name == "settle":
                disp = np.linalg.norm(ends - rest_authored, axis=1)
                hold["settle_max"] = max(hold["settle_max"], float(disp.max()) if disp.size else 0.0)
                if last:
                    hold["final_max"] = float(disp.max()) if disp.size else 0.0
                    hold["final_mean"] = float(disp.mean()) if disp.size else 0.0
                    per_tree: dict = {}
                    for tree_name, d in zip(tip_tree, disp):
                        per_tree[tree_name] = max(per_tree.get(tree_name, 0.0), float(d))
                    hold["per_tree"] = {k: round(v, 4) for k, v in per_tree.items()}
                    tip_settled = ends.copy()
                    if args.still:
                        draw_growth(state["t"])
                        rep.orchestrator.step(rt_subframes=max(args.subframes, 32), pause_timeline=True)
                        print(f"[wind] still {'written' if save_frame(Path(args.still)) else 'FAILED'}: {args.still}",
                              flush=True)
            else:
                disp = np.linalg.norm(ends - tip_settled, axis=1)
            if disp.size:
                seg["tip_max_m"] = max(seg["tip_max_m"], float(disp.max()))
                acc += float(disp.mean())
                n += 1
            seg["wind_peak_ms"] = max(seg["wind_peak_ms"],
                                      float(np.linalg.norm(state["v"])))
            velocities = view.get_velocities()
            if flutter_pieces:
                update_flutter(state["t"], velocities)
            speeds = np.linalg.norm(velocities[:, :3], axis=1)
            if speeds.max() > EXPLOSION_SPEED:
                stable = False
            if fruit_view is not None and (last or n % 10 == 0):
                seg["apples_detached"] = max(seg["apples_detached"], apples_detached(T))
            if last or not stable:
                break
        seg["tip_mean_m"] = acc / max(n, 1)
        seg["sim_seconds"] = round(state["t"] - t_start, 4)
        seg["physics_steps"] = state["steps"] - steps_start
        for k in before:
            seg["contacts_gained"][k] = contacts[k] - before[k]
        segments.append(seg)
        label = "settle" if direction is None else f"wind {direction:.0f} deg"
        print(f"[wind] {label:<14} {seg['sim_seconds']:5.2f} s  peak |v|={seg['wind_peak_ms']:5.1f} m/s  "
              f"tip max={seg['tip_max_m']:.3f} m mean={seg['tip_mean_m']:.3f} m  "
              f"contacts intra/inter/ground="
              f"{seg['contacts_gained']['intra']}/{seg['contacts_gained']['inter']}"
              f"/{seg['contacts_gained']['ground']}"
              + (f"  apples detached={seg['apples_detached']}/{len(apples)}" if apples else ""),
              flush=True)
        if name == "settle":
            # No wind yet: anything that moved was not at rest in the asset.
            if seg["apples_detached"]:
                print(f"[wind] WARNING: {seg['apples_detached']} apple(s) detached with no wind: "
                      "the asset is not at rest (stems loaded at the start)", flush=True)
            if hold["final_max"] is not None and hold["final_max"] > REST_DRIFT_WARN_M:
                print(f"[wind] WARNING: tips drifted {hold['final_max'] * 1e3:.0f} mm with no wind: "
                      "the asset is not at rest (gravity compensation off, organs swinging, or apples "
                      "bending the branches: the rest angles hold the wood alone)", flush=True)
        if not stable:
            print("[wind] instability detected; stopping", flush=True)
            break
    wall = time.time() - wall0
    if hold["final_max"] is not None:
        worst = sorted(hold["per_tree"].items(), key=lambda kv: -kv[1])[:3]
        print(f"[wind] rest-pose hold: tips drift {hold['final_max'] * 1e3:.1f} mm max / "
              f"{hold['final_mean'] * 1e3:.1f} mm mean from the authored pose after settling; "
              f"worst trees {[(k, round(v * 1e3, 1)) for k, v in worst]} mm", flush=True)

    growth_record = None
    if apples and args.fruit_grow > 0.0:
        names = [p.rsplit("/", 1)[-1] for p in f_paths]
        built_kg = f_masses / f_scale
        rest = np.array([n not in grow_own for n in names])     # the apples that grow by --fruit-grow-from and --fruit-mass-scale

        def kg_at(t):
            """The mass of every apple at time t [kg]."""
            return built_kg * grown_size(t, args.fruit_grow, f_from, f_grown) ** 3

        # The size and the weight of an apple when the first joint broke (None when none did): what the branch bore.
        t_b = branches["first_break_t"]
        at_break = grown_size(t_b, args.fruit_grow, args.fruit_grow_from, args.fruit_mass_scale ** (1.0 / 3.0)) if t_b is not None else None
        growth_record = {"seconds": args.fruit_grow, "size_from": args.fruit_grow_from, "size_to": round(args.fruit_mass_scale ** (1.0 / 3.0), 4),
                         "mass_kg_from": round(float(kg_at(0.0)[rest].mean()), 4) if rest.any() else None,
                         "mass_kg_to": round(float(f_masses[rest].mean()), 4) if rest.any() else None,
                         "drawn_at_size": len(grown_apples),
                         "size_at_first_break": round(at_break, 4) if at_break is not None else None,
                         "mass_kg_at_first_break": round(float(kg_at(t_b)[rest].mean()), 4) if t_b is not None and rest.any() else None,
                         "by_apple": {n: {"size_from": float(f_from[i]), "size_to": round(float(f_grown[i]), 4),
                                          "mass_kg_from": round(float(kg_at(0.0)[i]), 4), "mass_kg_to": round(float(f_masses[i]), 4)}
                                      for i, n in enumerate(names) if n in grow_own},
                         # the stems that the sustained rule released: when, and what the apple weighed then
                         "stems_released": [{"apple": names[i], "t": round(t, 3), "mass_kg": round(float(kg_at(t)[i]), 4),
                                             "weight_n": round(float(kg_at(t)[i]) * ramp["g"], 2)} for i, t in stems["broken_log"]]}
    result = {
        "scene": str(scene_path),
        "trees": len(trees),
        "links": len(paths),
        "builder_versions": builder_versions,
        "physics_hz": args.physics_hz,
        "fps": fps,
        "seconds_per_update": round(dt_update, 6) if dt_update else None,
        "updates": updates,
        "sim_seconds": round(state["t"], 3),
        "physics_steps": state["steps"],
        "wall_seconds": round(wall, 2),
        "realtime_factor": round(state["t"] / wall, 3) if wall > 0 else None,
        "ms_per_physics_step_wall": round(1000.0 * wall / max(state["steps"], 1), 3),
        "recording": bool(args.record),
        "wind": {"speed": args.wind_speed, "dirs_deg": args.wind_dirs,
                 "gust": args.gust, "tau": args.gust_tau, "cd": args.cd,
                 "organ_area_total_m2": round(total_organ_area, 4)},
        "rest_pose_hold_m": {k: (v if isinstance(v, dict) else (round(v, 4) if v is not None else None))
                             for k, v in hold.items()},
        "apples": {"count": len(apples), "cd": args.fruit_cd, "ramp_s": args.fruit_ramp, "mass_scale": args.fruit_mass_scale,
                   "growth": growth_record,
                   "mass_kg": (round(float(f_masses.mean()), 4) if apples else None),
                   "retention_force_n": sorted({round(a["retention"], 3) for a in apples.values() if math.isfinite(a["retention"])}),
                   "hold_s": (sorted(set(stems["monitor"].hold.round(4).tolist())) if stems["monitor"] is not None else None),
                   "physx_break_force_n": sorted({round(a["break_force"], 3) for a in apples.values()}),
                   "detached_final": apples_detached(view.get_transforms()) if apples else 0,
                   "broken_by_hold": stems["broken_by_hold"],
                   "peak_stem_force_n": (round(float(stems["monitor"].peak.max()), 3) if stems["monitor"] is not None and len(stems["monitor"].peak) else None),
                   "first_detach_t": round(stems["first_detach_t"], 3) if stems["first_detach_t"] else None},
        "branches": {"break_rule": bool(args.branch_break), "hold_s": args.branch_hold if args.branch_break else None,
                     "broken": branches["broken"], "first_break_t": branches["first_break_t"],
                     "releasable_joints": len(branches["releasable"]["joints"]) if branches["releasable"] else 0,
                     "peak_bending_over_rupture": branch_peak()},
        "segments": segments,
        "contacts_total": {k: contacts[k] for k in ("intra", "inter", "ground", "other")},
        "max_impulse_Ns": round(contacts["max_impulse"], 5),
        "min_separation_m": round(contacts["min_separation"], 5),
        "inter_tree_pairs": sorted("+".join(p) for p in contacts["pairs"]),
        "stable": stable,
    }
    print("[wind] RESULT " + json.dumps(result), flush=True)
    if args.metrics_json:
        out = Path(args.metrics_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(f"[wind] wrote {out}", flush=True)

    if args.record and frame_dir and any(frame_dir.iterdir()):
        mp4 = Path(args.record) / "wind.mp4"
        # Encode at the capture rate, so playback is real time even when an update advanced more than 1/fps.
        encode_fps = frame_index / state["t"] if state["t"] > 0 and frame_index else fps
        if abs(encode_fps - fps) > 0.5:
            print(f"[wind] captured {frame_index} frames over {state['t']:.2f} s: encoding at "
                  f"{encode_fps:.2f} fps instead of {fps}", flush=True)
        cmd = ["ffmpeg", "-y", "-framerate", f"{encode_fps:.4f}", "-i",
               str(frame_dir / "f_%05d.png"), "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "18",
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            print(f"[wind] wrote {mp4} ({frame_index} frames)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[wind] ffmpeg failed ({exc}); frames kept in {frame_dir}",
                  flush=True)

    if args.hold and not args.headless and stable:
        print("[wind] holding: wind stays on, close the window to finish", flush=True)
        while simulation_app.is_running():
            simulation_app.update()
            if flutter_pieces:
                update_flutter(state["t"], view.get_velocities())
    del step_sub, contact_sub
    timeline.stop()
    return 0 if stable else 2


# SimulationApp.close() can end the process on its own, which would hide an
# exception raised inside main(): report it before closing.
code = 1
try:
    code = main()
except BaseException:  # noqa: BLE001
    import traceback

    traceback.print_exc()
    print("[wind] FAILED (see traceback above)", flush=True)
finally:
    simulation_app.close()
sys.exit(code)
