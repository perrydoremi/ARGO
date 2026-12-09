"""Isaac Sim renders of the composed scene from the recovered cameras.

They go through the run's Isaac scene service (``argo.isaac``) or, with ``ARGO_ISAAC_SERVICE=0``, one
``scripts/isaac_render.py`` launch per call.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path

from argo import config

log = logging.getLogger("argo.render")


AGENT_RENDERS = "renders_agent"   #: the agents' preview renders (tune, gain fit, generative): never in ``renders/``


def agent_renders(row: str, scene: str) -> Path:
    return config.scene_dir(row, scene) / AGENT_RENDERS


def other_size(renders_dir: Path, size, mine=lambda f: True) -> list:
    """The existing renders (of the cameras ``mine`` selects) whose resolution is not ``size`` (width, height): a render at
    another size would be scored at that size."""
    from PIL import Image
    out = []
    for f in (f for f in renders_dir.glob("*_rgb.png") if mine(f)) if renders_dir.exists() else []:
        try:
            if Image.open(f).size != tuple(size):
                out.append(f)
        except OSError:
            out.append(f)
    return out


def stale(scene_dir: Path, renders_dir: Path) -> bool:
    """True when scene.usd is newer than the existing renders."""
    usd = scene_dir / "scene.usd"
    pngs = list(renders_dir.glob("*_rgb.png")) if renders_dir.exists() else []
    return bool(pngs) and usd.exists() and usd.stat().st_mtime > max(p.stat().st_mtime for p in pngs)


def render(row: str, kinds=("frame", "rectified"), captures=None, names=None, every: int = 1,
           size=(600, 960), subframes: int = 32, renderer: str = "RayTracedLighting", force: bool = False,
           scene_dir: Path | None = None, renders_dir: Path | None = None, max_renders: int = 0, scene: str = config.FINAL_SCENE,
           camera: str | None = None, all_frames: bool = False) -> Path:
    """Render the scene's cameras through Isaac into ``scenes/<scene>/renders/``. ``camera`` names a preset (``cameras.PRESETS``)
    that is rendered as stereo pairs on the filmed poses into ``renders_<preset>/``. With ``all_frames`` the frames the SfM
    skipped are rendered too (kind ``frame_eval``, ``cameras_all.json``), so that every frame of the walk has a render."""
    scene_dir = scene_dir or config.scene_dir(row, scene)
    renders_dir = renders_dir or scene_dir / f"renders{'_' + camera if camera else ''}"
    cameras_file = scene_dir / "cameras.json"
    if all_frames:
        from argo import cameras as cameras_mod
        cameras_file = cameras_mod.all_frames_file(row, scene)
        kinds = tuple(kinds) + (("frame_eval",) if "frame" in kinds and "frame_eval" not in kinds else ())
    if camera:
        from argo import cameras as cameras_mod
        spec = cameras_mod.PRESETS[camera]
        cams = json.loads(cameras_file.read_text())
        pairs = cameras_mod.with_preset(cams["cameras"], camera, kinds=tuple(k for k in kinds if k != "overview"))
        cameras_file = scene_dir / f"cameras_{camera}.json"
        cameras_file.write_text(json.dumps(dict(cams, preset=spec, cameras=pairs), indent=1))
        kinds = (f"{camera}_left", f"{camera}_right")
        size = spec["size"]
        if names:       # the filmed cameras' names select their stereo pairs
            wanted = set(names)
            names = [p["name"] for p in pairs if p["source_camera"] in wanted or p["name"] in wanted]
            if not names:
                raise ValueError(f"{row}: none of the cameras {sorted(wanted)} has a {camera} pair in {cameras_file.name}")
    kind_of = {c["name"]: c["kind"] for c in json.loads(cameras_file.read_text())["cameras"]}
    mine = lambda f: kind_of.get(f.name[:-len("_rgb.png")]) in kinds    # only the kinds asked for are ever removed
    if force or stale(scene_dir, renders_dir):
        # Forced names are redone alone. A stale scene redoes the kinds asked for.
        only = set(names) if names and not stale(scene_dir, renders_dir) else None
        for f in renders_dir.glob("*_rgb.png"):
            if mine(f) and (only is None or f.name[:-len("_rgb.png")] in only):
                f.unlink()
    wrong = other_size(renders_dir, size, mine)
    for f in wrong:
        f.unlink()
    if wrong:
        log.info("%s: %d renders at another resolution than %dx%d removed and redone", row, len(wrong), *size)
    from argo import isaac
    if isaac.enabled():
        t0 = time.time()
        res = isaac.bridge().render_cameras(scene_dir / "scene.usd", cameras_file, renders_dir, kinds=list(kinds), captures=captures, names=names,
                                            every=every, max=max_renders, size=list(size), subframes=subframes, renderer=renderer)
        if res.get("status") != "ok":
            raise RuntimeError(f"{row}: the Isaac scene service failed to render {scene_dir / 'scene.usd'}: {res.get('error')} (log {isaac.service_log()})")
        log.info("%s: %d of %d cameras rendered into %s in %.0f s (%s)", row, res["rendered"], res["selected"], renders_dir, time.time() - t0, scene_dir.name)
        return renders_dir
    cmd = [str(config.PROJECT_ROOT / "scripts" / "run_isaac.sh"), str(config.PROJECT_ROOT / "scripts" / "isaac_render.py"),
           "--scene", str(scene_dir / "scene.usd"), "--cameras", str(cameras_file), "--out", str(renders_dir),
           "--kinds", *kinds, "--every", str(every), "--size", str(size[0]), str(size[1]),
           "--subframes", str(subframes), "--renderer", renderer]
    if captures:
        cmd += ["--captures", *captures]
    if names:
        cmd += ["--names", *names]
    if max_renders:
        cmd += ["--max", str(max_renders)]
    log.info("%s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return renders_dir
