#!/usr/bin/env python3
"""Isaac Sim scene service: a headless Isaac Sim that builds a scene from its JSON, renders it and runs its physics.

Launch it with ``scripts/run_isaac_service.sh``. It speaks newline-delimited JSON over TCP:

  {"command": "ping"}
  {"command": "build_scene",  "scene_json_path": "..."}
  {"command": "render_views", "out_dir": "..."}        top-down, corners, corridor
  {"command": "simulate",     "steps": 120, "translation_threshold": 0.2}
  {"command": "render_cameras", "scene_usd": "...", "cameras_file": "...", "out_dir": "...", "names": [...], ...}
                                                       the recovered cameras of a composed scene (render_cameras.render_request)

The port is ``SCENESIM_ISAAC_PORT`` (``scripts/run_isaac_service.sh`` sets it from scenesim/config.json when unset). The pipeline starts one service per run (``argo.isaac``).
It runs on the GPUs of ``ARGO_ISAAC_GPUS`` or ``ARGO_GPUS`` (``argo.gpus``).
"""

from isaacsim import SimulationApp

import json
import math
import os
import socket
import sys
import time
import traceback
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.environ.get("SCENESIM_ISAAC_PORT", "8766"))
RENDER_RESOLUTION = (1280, 960)
TOP_VIEW_HEIGHT = 45.0
CORRIDOR_CAMERA_HEIGHT = 1.5
#: A joint that breaks below this force hangs a detachable organ (fruit), not a link of the plant.
DETACHABLE_BREAK_FORCE_MAX_N = 1000.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from argo import gpus  # noqa: E402

CONFIG = {"renderer": "RayTracedLighting", "headless": True}
simulation_app = SimulationApp(launch_config=gpus.isaac_config(CONFIG))

import omni.log  # noqa: E402


def _exit_on_fatal(*msg):
    """A fatal message from Isaac leaves the app unable to answer: exit at once, so the client sees the service end instead
    of waiting out its timeout. ``msg``: channel, level, module, file, function, line, message, pid, tid, time."""
    if len(msg) > 6 and msg[1] == omni.log.Level.FATAL:
        sys.stderr.write(f"[isaac_scene_service] fatal from {msg[0]}: {msg[6]}; exiting\n")
        sys.stderr.flush()
        os._exit(FATAL_EXIT_CODE)


FATAL_EXIT_CODE = 70
_FATAL_CONSUMER = omni.log.get_log().add_message_consumer(_exit_on_fatal)

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from scenesim import scene_builder  # noqa: E402
from scenesim.config import assets_root  # noqa: E402
from scenesim.isaac_service import render_cameras  # noqa: E402

render_cameras.require_isaacsim_pin()     # every command of this service: renders, scene builds and physics

_state = {"scene": None, "scene_json_path": None, "prim_paths": {}}


def _stage():
    return omni.usd.get_context().get_stage()


def _new_stage():
    context = omni.usd.get_context()
    context.new_stage()
    return context.get_stage()


def _assets_root() -> Path:
    return assets_root()


def _bbox(stage, prim_path):
    """World-aligned bounding range of a prim, or None when it has no geometry."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    rng = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        .ComputeWorldBound(prim)
        .ComputeAlignedRange()
    )
    return None if rng.IsEmpty() else rng


# ------------------------------------------------------------------- commands
def cmd_ping(_req):
    return {"status": "ok", "message": "isaac scene service alive"}


def cmd_build_scene(req):
    scene_json_path = req["scene_json_path"]
    with open(scene_json_path) as f:
        scene = json.load(f)
    stage = _new_stage()
    prim_paths = scene_builder.build_scene(stage, scene, _assets_root())
    for _ in range(12):      # let references and materials resolve
        simulation_app.update()
    _state.update(scene=scene, scene_json_path=scene_json_path, prim_paths=prim_paths)
    return {"status": "ok", "num_objects": len(prim_paths), "num_articulated": len(_articulated_plants(stage, prim_paths)),
            "scene_id": scene.get("id")}


def _articulated_plants(stage, prim_paths) -> dict:
    """object_id -> prim path of the plants built from their physics asset."""
    return {
        oid: path for oid, path in prim_paths.items()
        if scene_builder.is_articulated(stage.GetPrimAtPath(path))
    }


def _require_scene():
    if _state["scene"] is None:
        raise RuntimeError("no scene built yet; send build_scene first")


# ------------------------------------------------------------------- renders
def _make_camera(stage, path, spec):
    """A camera from ``translation`` + ``rotation`` (xyz degrees). It is orthographic with ``ortho_aperture``."""
    cam = UsdGeom.Camera.Define(stage, Sdf.Path(path))
    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*spec["translation"]))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(*spec["rotation"]))
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.1, 10000.0))
    if spec.get("ortho_aperture") is not None:
        cam.CreateProjectionAttr().Set(UsdGeom.Tokens.orthographic)
        cam.CreateHorizontalApertureAttr().Set(spec["ortho_aperture"])
        cam.CreateVerticalApertureAttr().Set(spec["ortho_aperture"])
    else:
        cam.CreateProjectionAttr().Set(UsdGeom.Tokens.perspective)
        cam.CreateFocalLengthAttr().Set(float(spec.get("focal_length", 18.0)))
    return path


def _scene_view_specs(scene):
    """The field from above and from two corners, and a corridor at eye height."""
    fw, fl = scene.get("field_size", [50.0, 50.0])
    half = max(fw, fl) / 2.0
    specs = [
        {"name": "top_down", "translation": (0.0, 0.0, TOP_VIEW_HEIGHT), "rotation": (0.0, 0.0, 0.0),
         "ortho_aperture": (max(fw, fl) + 6.0) * 10.0},
        {"name": "corner_south_west", "translation": (-half * 0.9, -half * 0.9, 10.0),
         "rotation": (65.0, 0.0, -45.0), "focal_length": 16.0},
        {"name": "corner_north_east", "translation": (half * 0.9, half * 0.9, 10.0),
         "rotation": (65.0, 0.0, 135.0), "focal_length": 16.0},
    ]
    rows = scene.get("metadata", {}).get("rows", [])
    if len(rows) >= 2:
        r0, r1 = rows[0], rows[1]
        corridor_off = (float(r0["offset"]) + float(r1["offset"])) / 2.0
        start = float(min(r0["start"], r1["start"])) - 4.5
        specs.append({"name": "corridor", "translation": (start, corridor_off, CORRIDOR_CAMERA_HEIGHT), "rotation": (90.0, 0.0, -90.0),
                      "focal_length": 14.0})
    return specs


def _render(stage, specs, out_dir: Path) -> dict:
    """One RGB frame per camera spec. Returns name -> png path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rep.orchestrator.set_capture_on_play(False)
    # RTX real-time is denoised only under DLSS or DLAA anti-aliasing. DLAA is set here, as in render_cameras.apply_renderer.
    carb.settings.get_settings().set("/rtx-transient/post/aa/limitedOps", False)
    carb.settings.get_settings().set("/rtx/post/aa/op", 4)
    render_products, annotators, names = [], [], []
    for spec in specs:
        cam_path = _make_camera(stage, f"/World/ViewCameras/{spec['name']}", spec)
        rp = rep.create.render_product(cam_path, RENDER_RESOLUTION, name=f"view_{spec['name']}")
        annot = rep.AnnotatorRegistry.get_annotator("rgb")
        annot.attach(rp)
        render_products.append(rp)
        annotators.append(annot)
        names.append(spec["name"])

    for _ in range(8):
        simulation_app.update()
    frames = render_cameras.step_frames(simulation_app, annotators, 16)

    saved = {}
    for name, frame in zip(names, frames):
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
        path = out_dir / f"{name}.png"
        Image.fromarray(arr.astype(np.uint8)).save(path)
        saved[name] = str(path)

    for rp in render_products:
        rp.destroy()
    if stage.GetPrimAtPath("/World/ViewCameras").IsValid():
        stage.RemovePrim("/World/ViewCameras")
    return saved


def cmd_render_views(req):
    _require_scene()
    return {"status": "ok", "images": _render(_stage(), _scene_view_specs(_state["scene"]), Path(req["out_dir"]))}


def cmd_render_cameras(req):
    """The recovered cameras of a composed scene (its USD opened here, which replaces any scene built for the physics)."""
    _state.update(scene=None, scene_json_path=None, prim_paths={})
    return {"status": "ok", **render_cameras.render_request(simulation_app, req)}


# ------------------------------------------------------------------- physics
def _grounding_issues(stage, prim_paths, float_tol=0.15, bury_tol=0.35):
    """Objects floating above or buried under the ground level z = 0 (wires are skipped)."""
    issues = []
    for obj_id, prim_path in prim_paths.items():
        if prim_path.startswith(scene_builder.WIRES_SCOPE):
            continue
        if not stage.GetPrimAtPath(prim_path).IsValid():
            issues.append({"object_id": obj_id, "status": "missing_prim"})
            continue
        rng = _bbox(stage, prim_path)
        if rng is None:
            continue
        min_z = float(rng.GetMin()[2])
        if min_z > float_tol:
            issues.append({"object_id": obj_id, "status": "floating", "base_z": round(min_z, 3)})
        elif min_z < -bury_tol:
            issues.append({"object_id": obj_id, "status": "buried", "base_z": round(min_z, 3)})
    return issues


def _detachable_bodies(stage, prim_path) -> set:
    """Bodies on a breakable joint (detachable fruit)."""
    detachable = set()
    for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        force = prim.GetAttribute("physics:breakForce")
        if force and force.HasAuthoredValue() and 0.0 < float(force.Get()) < DETACHABLE_BREAK_FORCE_MAX_N:
            for target in UsdPhysics.Joint(prim).GetBody1Rel().GetTargets():
                detachable.add(target.pathString)
    return detachable


def _body_positions(stage, prim_path, cache, skip=frozenset()) -> dict:
    """World position of every rigid body under a prim."""
    positions = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(prim_path)):
        path = prim.GetPath().pathString
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and path not in skip:
            t = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
            positions[path] = (float(t[0]), float(t[1]), float(t[2]))
    return positions


def _drift(before: dict, after: dict) -> tuple:
    """(max body displacement in m, healthy). A vanished or NaN body is unhealthy."""
    worst = 0.0
    for path, p0 in before.items():
        p1 = after.get(path)
        if p1 is None or any(math.isnan(v) for v in p1):
            return float("inf"), False
        worst = max(worst, math.dist(p0, p1))
    return worst, True


def cmd_simulate(req):
    """Grounding of every solid object, then ``steps`` updates of the timeline: an articulation whose links moved more
    than ``translation_threshold`` or went NaN is unstable. Bodies on breakable joints (detachable fruit) are left out.
    The stage is rebuilt from the JSON afterwards."""
    _require_scene()
    steps = int(req.get("steps", 120))
    t_thresh = float(req.get("translation_threshold", 0.2))
    stage = _stage()
    prim_paths = _state["prim_paths"]

    grounding = _grounding_issues(stage, prim_paths)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    detachable = {oid: _detachable_bodies(stage, path) for oid, path in prim_paths.items()}
    bodies_before = {oid: _body_positions(stage, path, cache, skip=detachable[oid]) for oid, path in prim_paths.items()}
    bodies_before = {oid: b for oid, b in bodies_before.items() if b}

    sim_seconds = 0.0
    bodies_after = {}
    if bodies_before:
        timeline = omni.timeline.get_timeline_interface()
        t0 = time.time()
        timeline.play()
        for _ in range(steps):
            simulation_app.update()
        sim_seconds = time.time() - t0
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        bodies_after = {oid: _body_positions(stage, prim_paths[oid], cache, skip=detachable[oid]) for oid in bodies_before}
        timeline.stop()

    unstable = []
    drifts = {}
    for oid, before in bodies_before.items():
        worst, healthy = _drift(before, bodies_after.get(oid, {}))
        drifts[oid] = {"max_link_drift_m": round(worst, 4) if healthy else None, "num_links": len(before)}
        if not healthy or worst > t_thresh:
            unstable.append(oid)

    cmd_build_scene({"scene_json_path": _state["scene_json_path"]})

    worst_links = sorted(drifts.items(), key=lambda kv: kv[1]["max_link_drift_m"] if kv[1]["max_link_drift_m"] is not None else float("inf"),
                         reverse=True)[:3]
    return {
        "status": "ok",
        "steps": steps,
        "sim_seconds": round(sim_seconds, 1),
        "num_objects": len(prim_paths),
        "num_articulated": len(bodies_before),
        "num_links": sum(len(v) for v in bodies_before.values()),
        "num_detachable_excluded": sum(len(v) for v in detachable.values()),
        "stable": bool(bodies_before) and not unstable and not grounding,     # nothing simulated is not stable
        "grounding_issues": grounding[:10],
        "unstable_objects": unstable[:10],
        "worst_link_drift": dict(worst_links),
    }


HANDLERS = {"ping": cmd_ping, "build_scene": cmd_build_scene, "render_views": cmd_render_views, "simulate": cmd_simulate,
            "render_cameras": cmd_render_cameras}


def serve():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(4)
    server.settimeout(0.1)
    print(f"[isaac_scene_service] listening on {HOST}:{PORT}", flush=True)

    while simulation_app.is_running():
        try:
            conn, _addr = server.accept()
        except socket.timeout:
            simulation_app.update()
            continue
        try:
            conn.settimeout(30.0)
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(1 << 20)
                if not chunk:
                    break
                buf += chunk
            if not buf.strip():
                continue
            req = json.loads(buf.decode())
            command = req.get("command", "")
            handler = HANDLERS.get(command)
            t0 = time.time()
            if handler is None:
                resp = {"status": "error", "error": f"unknown command '{command}'"}
            else:
                try:
                    resp = handler(req)
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    resp = {"status": "error", "error": str(exc)}
            if command != "ping":
                print(
                    f"[isaac_scene_service] {command}: {resp.get('status')} "
                    f"in {time.time() - t0:.1f}s",
                    flush=True,
                )
            conn.sendall((json.dumps(resp) + "\n").encode())
        except Exception as exc:  # noqa: BLE001
            carb.log_error(f"[isaac_scene_service] connection error: {exc}")
        finally:
            conn.close()


if __name__ == "__main__":
    try:
        serve()
    except KeyboardInterrupt:
        pass
    finally:
        simulation_app.close()
