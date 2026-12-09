"""Recovered cameras in the scene frame (x along the row, y across, z up, metres) and the pinhole model.

Camera records are dicts: ``R_wc`` (world to camera, +Z forward, +Y down), ``C``, ``K``, ``dist``, ``size``, the ``capture``,
and the ``kind`` (frame, rectified, frame_eval, overview).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from argo import config

from reconstruction import recon

log = logging.getLogger("argo.cameras")

def camera_name(capture: str, stem: str) -> str:
    return f"{capture}__{stem}"


def cameras_in_scene(capture: str, shift, all_frames: bool = False) -> list:
    """The cameras of ``capture`` in the scene frame, which is the row frame moved by ``shift``. They are every registered
    frame (kind ``frame``) and every rectified left camera (``rectified``). With ``all_frames`` the frames the SfM skipped
    are added (``frame_eval``). ``reconstruction.register`` localises them and ``pose_source`` says registered or
    interpolated."""
    model, frame = recon.load_model(capture)
    config.setup_reconstruction()
    from reconstruction import sfm
    s = float(frame["scale_m_per_unit"])
    R_row = np.array(frame["R"])
    t_row = np.array(frame["t"])
    K, dist = sfm.intrinsics(model["camera"])
    W, H = model["camera"]["width"], model["camera"]["height"]
    from reconstruction.geometry import frame_bend, unbend, unbend_rotation
    bend = frame_bend(frame)
    origin_u = np.array([frame.get("x0_units", 0.0), frame.get("y_row_units", 0.0), 0.0])
    shift = np.asarray(shift, float)

    def to_scene(C_sfm, R_wc_sfm):
        """Takes a camera through the same unbending as the cloud (``geometry.unbend``) into the metric row frame and then
        applies the scene shift. The unbending moves its centre and turns its orientation by the map's rotation there."""
        Cu = R_row @ C_sfm + t_row
        R_wc = R_wc_sfm @ R_row.T @ unbend_rotation(Cu[0], bend).T
        C = (unbend(Cu, bend)[0] - origin_u) * s + shift
        return C, R_wc

    cams = []
    for i, name in enumerate(model["names"]):
        stem = Path(name).stem
        C, R_wc = to_scene(model["C"][i], model["R"][i])
        cams.append({"name": camera_name(capture, stem), "kind": "frame", "capture": capture, "frame": name, "index": i,
                     "R_wc": R_wc.tolist(), "C": C.tolist(), "K": K.tolist(), "dist": dist.tolist(), "size": [W, H]})
    for pd in recon.pair_dirs(capture):
        meta = json.loads((pd / "meta.json").read_text())
        C, R_wl = to_scene(np.array(meta["C_l"]), np.array(meta["R_wl"]))
        f = W / meta["size"][0]      # the pairs are at the frames' full resolution, the cameras at the working size
        Kr = (np.asarray(meta["K"], float) * np.array([[f, 1, f], [1, f, f], [1, 1, 1]])).tolist()
        cams.append({"name": camera_name(capture, pd.name), "kind": "rectified", "capture": capture, "frame": meta["left_frame"],
                     "pair_dir": str(pd),
                     "R_wc": R_wl.tolist(), "C": C.tolist(), "K": Kr, "dist": [0, 0, 0, 0], "size": [W, H],
                     "baseline_m": float(meta["baseline_units"]) * s})
    if all_frames:
        extra = recon.all_frames(capture)
        if extra is None:
            raise FileNotFoundError(f"{capture}: the skipped frames are not localised yet (python -m argo.cli recon --all-frames)")
        for i, name in enumerate(extra["names"]):
            C, R_wc = to_scene(extra["C"][i], extra["R"][i])
            cams.append({"name": camera_name(capture, Path(name).stem), "kind": "frame_eval", "capture": capture, "frame": name, "index": i,
                         "frame_dir": "frames_eval", "pose_source": extra["source"][i],
                         "R_wc": R_wc.tolist(), "C": C.tolist(), "K": K.tolist(), "dist": dist.tolist(), "size": [W, H]})
    log.debug("%s: %d cameras in the scene frame (%d frames, %d rectified, %d skipped by the SfM)", capture, len(cams),
             sum(c["kind"] == "frame" for c in cams), sum(c["kind"] == "rectified" for c in cams), sum(c["kind"] == "frame_eval" for c in cams))
    return cams


def all_frames_file(row: str, scene: str = config.FINAL_SCENE) -> Path:
    """``scenes/<scene>/cameras_all.json``: the scene's cameras plus the frames the SfM skipped. It is written from
    ``cameras.json``'s shift and refreshed when the localisation or the scene's cameras are newer."""
    sd = config.scene_dir(row, scene)
    base, out = sd / "cameras.json", sd / "cameras_all.json"
    capture = config.fit_capture(row)
    src = config.recon_dir(capture) / "sfm" / "all_frames.npz"
    if not src.exists():
        raise FileNotFoundError(f"{row}: the skipped frames are not localised yet (python -m argo.cli recon --input {row} --all-frames)")
    if out.exists() and out.stat().st_mtime >= max(base.stat().st_mtime, src.stat().st_mtime):
        return out
    rec = json.loads(base.read_text())
    cams = cameras_in_scene(capture, rec["shift"], all_frames=True)
    out.write_text(json.dumps({"row": row, "shift": rec["shift"], "cameras": cams}, indent=1))
    log.info("%s: %d cameras (%d frames the SfM skipped) in %s", row, len(cams), sum(c["kind"] == "frame_eval" for c in cams), out)
    return out


# ------------------------------------------------------------------ camera presets: other cameras on the filmed poses
#: Stereo cameras that can replace the filmed camera's intrinsics on the filmed poses (left and right views).
PRESETS = {
    "zedx_mini": {"size": (1920, 1200), "hfov_deg": 110.0, "baseline_m": 0.05, "note": "ZED X Mini, 2.2 mm lens, HD1200"},
    "zedx_mini_4mm": {"size": (1920, 1200), "hfov_deg": 80.0, "baseline_m": 0.05, "note": "ZED X Mini, 4 mm lens, HD1200"},
}


def with_preset(cams: list, preset: str, kinds=("frame",)) -> list:
    """Every camera of ``kinds`` as a stereo pair of the preset camera at the filmed pose, with the preset's resolution and
    field of view. The right camera sits ``baseline_m`` along the camera's x axis."""
    spec = PRESETS[preset]
    W, H = spec["size"]
    f = 0.5 * W / np.tan(np.radians(0.5 * spec["hfov_deg"]))
    K = [[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]]
    out = []
    for c in cams:
        if c["kind"] not in kinds:
            continue
        R_wc = np.asarray(c["R_wc"], float)
        C = np.asarray(c["C"], float)
        for side, shift in (("left", 0.0), ("right", spec["baseline_m"])):
            out.append(dict(c, name=f"{c['name']}_{preset}_{side}", kind=f"{preset}_{side}", preset=preset, side=side, source_camera=c["name"],
                            C=(C + shift * R_wc[0]).tolist(), K=K, dist=[0.0, 0.0, 0.0, 0.0], size=[W, H], baseline_m=spec["baseline_m"]))
    return out


# ------------------------------------------------------------------ synthetic cameras
def look_at(eye, target, up=(0, 0, 1.0)):
    """COLMAP-convention (R_wc, C) of a camera at ``eye`` looking at ``target``."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_cw = np.stack([x, y, z], axis=1)
    return R_cw.T, eye


def overview_cameras(layout: dict, size=(1600, 1000), focal: float = 1100.0) -> list:
    """Four presentation views of a layout (oblique, row end, corridor, top), COLMAP convention."""
    xs = [o["x"] for o in layout["objects"] if o["kind"] == "tree"]
    ys = [o["y"] for o in layout["objects"] if o["kind"] == "tree"]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    length = max(xs) - min(xs)
    W, H = size
    K = [[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]]
    corridor_y = min(ys) + 0.5 * layout["row_spacing_m"]
    specs = {
        "overview_oblique": ((cx - 0.35 * length, min(ys) - 22.0, 14.0), (cx, cy, 1.0)),
        "overview_end": ((min(xs) - 14.0, cy - 2.0, 3.0), (cx, cy, 1.5)),
        "overview_corridor": ((min(xs) - 4.0, corridor_y, 1.5), (max(xs), corridor_y, 1.5)),
        "overview_top": ((cx, cy, 45.0), (cx, cy + 1e-3, 0.0)),
    }
    cams = []
    for name, (eye, target) in specs.items():
        R_wc, C = look_at(eye, target)
        cams.append({"name": name, "kind": "overview", "capture": None, "frame": None,
                     "R_wc": R_wc.tolist(), "C": C.tolist(), "K": K, "dist": [0, 0, 0, 0], "size": [W, H]})
    return cams


# ------------------------------------------------------------------ projection
def project(points: np.ndarray, cam: dict):
    """Pinhole projection of scene points: pixel columns ``u``, rows ``v`` and depth ``z`` (distortion ignored)."""
    R = np.asarray(cam["R_wc"], float)
    C = np.asarray(cam["C"], float)
    K = np.asarray(cam["K"], float)
    X = (np.asarray(points, float) - C) @ R.T
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * X[:, 0] / z + K[0, 2]
        v = K[1, 1] * X[:, 1] / z + K[1, 2]
    return u, v, z


def load(row: str, scene: str | None = config.FINAL_SCENE, all_frames: bool = False) -> list:
    """The cameras of a scene, or of the reconstruction (row frame) when ``scene`` is None. ``all_frames`` adds the frames
    the SfM skipped when the scene's ``cameras_all.json`` exists."""
    if scene is None:
        return json.loads((config.recon_dir(config.fit_capture(row)) / "cameras.json").read_text())["cameras"]
    f = config.scene_dir(row, scene) / "cameras_all.json"
    if not all_frames or not f.exists():
        f = config.scene_dir(row, scene) / "cameras.json"
    return json.loads(f.read_text())["cameras"]
