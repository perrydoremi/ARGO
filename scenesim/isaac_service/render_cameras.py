"""Rendering the recovered cameras of a scene inside a running Isaac Sim: the part ``scripts/isaac_render.py`` (one launch per
call) and the scene service (one launch per pipeline run) share. Import it only under Isaac's Python, after ``SimulationApp``
started.

Per camera: ``<name>_rgb.png``, ``<name>_depth.npy`` (distance to the image plane, m, float16), ``<name>_seg.png`` and
``<name>_seg.json`` (semantic ids and labels). One camera prim and one render product serve a whole call: a render
product per view leaks.
"""
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
import omni.replicator.core as rep
from PIL import Image
from pxr import Gf, Sdf, UsdGeom

CAMERA_PATH = "/World/ArgoCamera"


ISAACSIM_PIN = "6.0.1"     #: the Isaac Sim version the pipeline is pinned to, the one the paper uses
EMPTY_FRAME_TRIES = 10     #: render steps before an empty frame is an error


def isaacsim_version() -> str:
    """The Isaac Sim that runs, recorded in every camera's JSON so that a result can be traced to it. It is the pip install's
    version, or the ``VERSION`` file of a standalone ``ISAAC_SIM_PATH``, and "unknown" otherwise."""
    try:
        return importlib.metadata.version("isaacsim")
    except importlib.metadata.PackageNotFoundError:
        f = Path(os.environ.get("ISAAC_SIM_PATH", ".")) / "VERSION"
        return f.read_text().strip().split("-")[0].split("+")[0] if f.is_file() else "unknown"


def require_isaacsim_pin() -> None:
    """Refuse to run on any Isaac Sim but the pinned one."""
    v = isaacsim_version()
    if v.split(".")[:3] != ISAACSIM_PIN.split("."):
        raise RuntimeError(f"Isaac Sim {v} runs here, but the pipeline is pinned to {ISAACSIM_PIN} (isaacsim[all,extscache]=={ISAACSIM_PIN}.0)")
def apply_renderer(renderer: str = "RayTracedLighting") -> None:
    """The render settings of ``renderer``. RTX real-time is a path tracer whose denoiser runs only under DLSS or DLAA
    anti-aliasing, and DLAA renders black unless ``/rtx-transient/post/aa/limitedOps`` is false. So the preset is applied
    first and DLAA after it."""
    import carb.settings
    rep.orchestrator.set_capture_on_play(False)
    if renderer == "PathTracing":
        rep.settings.set_render_pathtraced(samples_per_pixel=64)
        return
    rep.settings.set_render_rtx_realtime()
    carb.settings.get_settings().set("/rtx-transient/post/aa/limitedOps", False)
    carb.settings.get_settings().set("/rtx/post/aa/op", 4)          # DLAA (0 off, 1 TAA, 2 FXAA, 3 DLSS, 4 DLAA)


def apply_settings(settings: list) -> None:
    """``KEY=VALUE`` carb render settings, e.g. ``/rtx/ambientOcclusion/enabled=false``."""
    import carb.settings
    cs = carb.settings.get_settings()
    for kv in settings or []:
        key, _, raw = kv.partition("=")
        val = {"true": True, "false": False}.get(raw.lower())
        if val is None:
            try:
                val = int(raw) if raw.lstrip("-").isdigit() else float(raw)
            except ValueError:
                val = raw
        cs.set(key, val)
        print(f"[render] setting {key} = {val!r}", flush=True)


def set_camera(camera: UsdGeom.Camera, cam: dict, aperture_mm: float) -> None:
    """Pose and intrinsics of one recovered camera (COLMAP convention: +Z forward, +Y down) on the USD camera (-Z, +Y up)."""
    R_wc = np.array(cam["R_wc"])
    C = np.array(cam["C"])
    R_usd = R_wc.T @ np.diag([1.0, -1.0, -1.0])
    m = np.eye(4)
    m[:3, :3] = R_usd.T      # row-vector matrix
    m[3, :3] = C
    xf = UsdGeom.Xformable(camera.GetPrim())
    ops = xf.GetOrderedXformOps()
    op = ops[0] if ops else xf.AddTransformOp()
    op.Set(Gf.Matrix4d(*m.flatten().tolist()))
    K = np.array(cam["K"])
    W, H = cam["size"]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    camera.GetProjectionAttr().Set(UsdGeom.Tokens.perspective)
    camera.GetFocalLengthAttr().Set(float(fx / W * aperture_mm))
    camera.GetHorizontalApertureAttr().Set(float(aperture_mm))
    camera.GetVerticalApertureAttr().Set(float(aperture_mm * H / W * fx / fy))
    # the aperture offsets shift the window by +offset with film +Y up
    camera.GetHorizontalApertureOffsetAttr().Set(float(-(cx - W / 2.0) / W * aperture_mm))
    camera.GetVerticalApertureOffsetAttr().Set(float((cy - H / 2.0) / W * aperture_mm * fx / fy))
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 2000.0))


def make_camera(stage, path: str = CAMERA_PATH) -> UsdGeom.Camera:
    camera = UsdGeom.Camera.Define(stage, Sdf.Path(path))
    UsdGeom.Xformable(camera.GetPrim()).AddTransformOp()
    for create in (camera.CreateProjectionAttr, camera.CreateFocalLengthAttr, camera.CreateHorizontalApertureAttr,
                   camera.CreateVerticalApertureAttr, camera.CreateHorizontalApertureOffsetAttr,
                   camera.CreateVerticalApertureOffsetAttr, camera.CreateClippingRangeAttr):
        create()
    return camera


def select_cameras(cams: list, kinds=("frame", "rectified"), captures=None, names=None, every: int = 1, maximum: int = 0) -> list:
    """The cameras of ``kinds`` (in that order) and of ``captures`` when given. They are those in ``names`` when given, else
    every ``every``-th, and at most ``maximum`` (0: all)."""
    selected = []
    for kind in kinds:
        of_kind = [c for c in cams if c["kind"] == kind]
        if captures:
            of_kind = [c for c in of_kind if c.get("capture") in captures]
        if names:
            selected += [c for c in of_kind if c["name"] in names]
        else:
            selected += of_kind[:: max(1, every)]
    if maximum:
        selected = selected[:maximum]
    return selected


def open_stage(simulation_app, path: str):
    """Open the USD and let its references resolve. Returns the stage."""
    import omni.usd
    ctx = omni.usd.get_context()
    ctx.open_stage(str(path))
    for _ in range(60):
        simulation_app.update()
    return ctx.get_stage()


def _annotator(simulation_app, name, **kw):
    for _ in range(60):      # the semantic annotators register after the app starts
        try:
            return rep.AnnotatorRegistry.get_annotator(name, **kw)
        except Exception:
            simulation_app.update()
    raise RuntimeError(f"Isaac Sim's built-in annotator {name} did not register; no render is written without it")


def step_frames(simulation_app, annotators, subframes: int) -> list:
    """Step the renderer and return the data of every annotator. The first render after Isaac starts can come back empty
    while the renderer is still loading, so an empty frame is stepped again, ``EMPTY_FRAME_TRIES`` times at most."""
    for _ in range(EMPTY_FRAME_TRIES):
        rep.orchestrator.step(rt_subframes=subframes, pause_timeline=True)
        data = [a.get_data() for a in annotators]
        if all(np.size(d["data"] if isinstance(d, dict) else d) for d in data):
            return data
        for _ in range(3):
            simulation_app.update()
    raise RuntimeError(f"Isaac Sim returned an empty image {EMPTY_FRAME_TRIES} times in a row")


def render_cameras(simulation_app, stage, todo: list, out: Path, size=(600, 960), subframes: int = 32, aperture_mm: float = 36.0) -> dict:
    """Render ``todo`` (camera records) from the open ``stage`` into ``out``. Returns the count and the seconds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not todo:
        return {"rendered": 0, "seconds": 0.0}
    camera = make_camera(stage)
    sizes = sorted({tuple(c["size"]) for c in todo})
    if len(sizes) > 1:
        print(f"[render] WARNING: cameras of several sizes {sizes}; all rendered at {tuple(size)}", flush=True)
    rp = rep.create.render_product(CAMERA_PATH, tuple(int(v) for v in size), name="argo")
    rgb = _annotator(simulation_app, "rgb")
    depth = _annotator(simulation_app, "distance_to_image_plane")
    seg = _annotator(simulation_app, "semantic_segmentation", init_params={"colorize": False})
    for a in (rgb, depth, seg):
        a.attach(rp)
    t0 = time.time()
    done = 0
    try:
        for cam in todo:
            name = cam["name"]
            set_camera(camera, cam, aperture_mm)
            for _ in range(3):
                simulation_app.update()
            arr, d, s = step_frames(simulation_app, (rgb, depth, seg), subframes)
            Image.fromarray(np.asarray(arr)[..., :3].astype(np.uint8)).save(out / f"{name}_rgb.png")
            d = np.asarray(d).astype(np.float32)
            np.save(out / f"{name}_depth.npy", d.astype(np.float16))
            ids = np.asarray(s["data"]).astype(np.uint32)
            labels = {str(k): v for k, v in s["info"].get("idToLabels", {}).items()}
            if ids.max(initial=0) > 65535:
                raise RuntimeError(f"semantic id {int(ids.max())} does not fit the 16-bit class mask")
            Image.fromarray(ids.astype(np.uint16)).save(out / f"{name}_seg.png")     # 16 bits: every tree has its own id, a row has over 255
            (out / f"{name}_seg.json").write_text(json.dumps({"idToLabels": labels, "kind": cam["kind"], "frame": cam.get("frame"),
                                                                "capture": cam.get("capture"), "size": list(size),
                                                                "K": cam["K"], "C": cam["C"], "R_wc": cam["R_wc"], "isaacsim": isaacsim_version()}))
            done += 1
            if done % 10 == 0 or done == 1:
                print(f"[render] {done}/{len(todo)} {name} ({(time.time() - t0) / done:.1f} s/frame)", flush=True)
    finally:
        for a in (rgb, depth, seg):
            try:
                a.detach(rp)
            except Exception:
                pass
        rp.destroy()
        if stage.GetPrimAtPath(CAMERA_PATH).IsValid():
            stage.RemovePrim(CAMERA_PATH)
    print(f"[render] done: {done} new renders in {time.time() - t0:.0f} s", flush=True)
    return {"rendered": done, "seconds": round(time.time() - t0, 1)}


def render_request(simulation_app, req: dict) -> dict:
    """One render job as the pipeline sends it: ``scene_usd``, ``cameras_file``, ``out_dir``, and the selection
    (``kinds``, ``captures``, ``names``, ``every``, ``max``), ``size``, ``subframes``, ``renderer``, ``aperture_mm``, ``settings``.
    Cameras whose RGB exists are skipped."""
    require_isaacsim_pin()     # never a render from another Isaac Sim
    cams = json.load(open(req["cameras_file"]))["cameras"]
    selected = select_cameras(cams, tuple(req.get("kinds") or ("frame", "rectified")), req.get("captures"), req.get("names"),
                              int(req.get("every", 1)), int(req.get("max", 0)))
    out = Path(req["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in selected if not (out / f"{c['name']}_rgb.png").exists()]
    print(f"[render] {len(selected)} cameras selected, {len(todo)} to render -> {out}", flush=True)
    if not todo:
        return {"selected": len(selected), "rendered": 0, "seconds": 0.0}
    stage = open_stage(simulation_app, req["scene_usd"])
    apply_renderer(req.get("renderer", "RayTracedLighting"))
    apply_settings(req.get("settings") or [])
    res = render_cameras(simulation_app, stage, todo, out, tuple(req.get("size") or (600, 960)), int(req.get("subframes", 32)),
                         float(req.get("aperture_mm", 36.0)))
    return {"selected": len(selected), **res}
