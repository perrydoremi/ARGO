"""The ``recon`` stage: runs the reconstruction (poses, stereo, fused cloud) on a capture and loads what it and the
foreground agent wrote (poses, cloud, ``layout.json``)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from argo import config

log = logging.getLogger("argo.recon")

STAGES = ("sfm", "stereo", "fuse")


def _products(capture: str) -> dict:
    rd = config.recon_dir(capture)
    newest_frame = config.newest(config.capture_frames(capture).glob("frame_*.png")) if config.capture_frames(capture).is_dir() else None
    manifest = rd / "stereo" / "manifest.json"
    stereo_done = False
    if manifest.exists():
        pairs = json.loads(manifest.read_text())
        stereo_done = bool(pairs) and all(Path(p["disp"]).exists() for p in pairs)
    # a product is done only when it is no older than what it was made from
    return {"sfm": config.is_fresh(rd / "sfm" / "model.npz", *([newest_frame] if newest_frame else [])),
            "stereo": stereo_done and config.is_fresh(manifest, rd / "sfm" / "model.npz"),
            "fuse": config.is_fresh(rd / "fused" / "cloud_units.ply", manifest),
            "layout": config.is_fresh(rd / "fused" / "layout.json", rd / "fused" / "cloud_units.ply")}


def run(capture: str, stage: str, force: bool = False) -> None:
    """Run one reconstruction stage on a capture (``reconstruction.cli.run_stage``, in this process)."""
    frames = config.capture_frames(capture)
    if not frames.is_dir():
        raise FileNotFoundError(f"no frames for capture {capture!r} at {frames}")
    config.setup_reconstruction()
    from reconstruction import cli
    log.info("reconstruction %s %s (frames %s)", stage, capture, frames)
    cli.run_stage(stage, capture, force)


def ensure(capture: str, force: bool = False) -> dict:
    """Run the stages whose products are missing or stale (all of them with ``force``). Returns which products are up
    to date, the foreground agent's ``layout.json`` included."""
    done = _products(capture)
    rd = config.recon_dir(capture)
    for stage in STAGES:
        if force or not done[stage]:
            stale = (stage == "sfm" and (rd / "sfm" / "model.npz").exists()) or (stage == "stereo" and (rd / "stereo" / "manifest.json").exists())
            run(capture, stage, force=(force or stale) and stage in ("sfm", "stereo"))   # a stale product is redone, a missing one resumed
            force = True  # everything downstream of a recomputed stage is stale
    return _products(capture)


def views(capture: str, force: bool = False) -> list:
    """The cameras in the row frame and the fused cloud's projections (``cameras.json``, ``depth_pc_fs/``) at the scale
    given in ``inputs.toml`` or the rough one. The ``reason`` stage redoes them at the scale it decides."""
    config.setup_reconstruction()
    from reconstruction import layout
    from reasoning.foreground import treebuild
    spec = config.input_of(capture)
    hyp = layout.hypotheses({"post_height_m": spec["post_height_m"], "scale_m_per_unit": spec.get("scale_m_per_unit")})
    st = layout.prepare(capture, hyp)
    scale, src = (float(hyp["scale_m_per_unit"]), "given") if hyp.get("scale_m_per_unit") else (st["s_rough"], "camera height (rough)")
    return treebuild.views(capture, st, {"scale": scale, "scale_source": src}, force=force)


# ------------------------------------------------------------------ products
def layout(capture: str) -> dict:
    """The row layout the foreground agent wrote: scale, posts, anchors, trees, wires, pipe (row frame, metres)."""
    return json.loads((config.recon_dir(capture) / "fused" / "layout.json").read_text())



def load_model(capture: str) -> tuple[dict, dict]:
    """COLMAP model (names, R, t, C, points, camera) and the row frame, through ``reconstruction.sfm``."""
    config.setup_reconstruction()
    from reconstruction import sfm
    return sfm.load_model(capture)


def frames_dir(capture: str) -> Path:
    return config.recon_dir(capture) / "frames_half"


def all_frames(capture: str) -> dict | None:
    """The skipped frames' poses (``sfm/all_frames.npz``), or None when ``reconstruction.register`` has not run."""
    config.setup_reconstruction()
    from reconstruction import register
    return register.load(capture)


def register_all_frames(capture: str, force: bool = False) -> dict:
    """Localise every skipped frame in the capture's SfM model (``reconstruction.register.run``)."""
    config.setup_reconstruction()
    from reconstruction import register
    log.info("reconstruction register %s", capture)
    return register.run(capture, force=force)


def pair_dirs(capture: str) -> list:
    """The stereo pair folders with a disparity map. With a manifest only its folders are taken (others may be on disk)."""
    rd = config.recon_dir(capture)
    manifest = rd / "stereo" / "manifest.json"
    if manifest.exists():
        dirs = sorted({Path(m["left"]).parent for m in json.loads(manifest.read_text())})
    else:
        pairs = rd / "stereo" / "pairs"
        dirs = sorted(pairs.iterdir()) if pairs.exists() else []
    return [d for d in dirs if (d / "meta.json").exists() and (d / "disp.npy").exists()]


def cloud(capture: str) -> tuple[np.ndarray, np.ndarray]:
    """The fused cloud in metres, row frame (x along the row with the first tree at 0, y across with the row line at 0, z up)."""
    config.setup_reconstruction()
    from reconstruction.geometry import read_ply_xyzrgb
    return read_ply_xyzrgb(config.recon_dir(capture) / "fused" / "cloud.ply")


def stereo_depth(pair_dir: Path, baseline_m: float, size=None) -> np.ndarray:
    """FoundationStereo's metric depth of the rectified left image (NaN where invalid), block-median downsampled to
    ``size`` (width, height) when given."""
    import cv2
    pair_dir = Path(pair_dir)
    meta = json.loads((pair_dir / "meta.json").read_text())
    disp = np.load(pair_dir / "disp.npy")
    depth = float(meta["K"][0][0]) * baseline_m / np.where(np.isfinite(disp) & (disp > 0.3), disp, np.nan)
    valid = cv2.imread(str(pair_dir / "valid.png"), cv2.IMREAD_GRAYSCALE)
    if valid is not None:
        depth[valid == 0] = np.nan
    if size is None or (depth.shape[1], depth.shape[0]) == tuple(size):
        return depth
    f = int(round(depth.shape[1] / size[0]))
    H, W = size[1] * f, size[0] * f
    blocks = depth[:H, :W].reshape(size[1], f, size[0], f).transpose(0, 2, 1, 3).reshape(size[1], size[0], f * f)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(blocks, axis=2).astype(np.float32)
