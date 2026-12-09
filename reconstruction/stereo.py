"""Stereo pairs and dense depth.

``select_pairs`` pairs each registered frame with a later one. The two frames are rectified with their SfM poses,
and FoundationStereo predicts the disparity of the left image.

Writes ``stereo/pairs/<key>/`` (images, validity mask, ``meta.json`` with the rectified left camera, ``disp.npy``) and
``stereo/manifest.json``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import config, sfm
from .geometry import rotation_angle_deg

log = logging.getLogger("reconstruction.stereo")


def frame_depths(model: dict) -> np.ndarray:
    """Median depth (SfM units) of the triangulated points seen by each frame."""
    n = len(model["names"])
    per_frame = [[] for _ in range(n)]
    pts = model["points"]
    for k, tr in enumerate(model["tracks"]):
        for i in tr:
            per_frame[i].append(k)
    depths = np.full(n, np.nan)
    for i in range(n):
        if per_frame[i]:
            P = pts[per_frame[i]] @ model["R"][i].T + model["t"][i]
            depths[i] = np.median(P[:, 2])
    ok = ~np.isnan(depths)
    depths[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), depths[ok])
    return depths


def select_pairs(model: dict, target_ratio: float = 0.09, max_gap: int = 14,
                 max_rot_deg: float = 12.0, max_forward_frac: float = 0.5) -> list:
    """(i, j) pairs: each frame with the partner whose baseline best matches ``target_ratio`` x its median depth,
    without too much rotation or forward motion."""
    R, C = model["R"], model["C"]
    depths = frame_depths(model)
    pairs = []
    for i in range(len(C)):
        best, best_err = None, np.inf
        for j in range(i + 1, min(len(C), i + max_gap + 1)):
            b = C[j] - C[i]
            dist = np.linalg.norm(b)
            if dist < 1e-9:
                continue
            b_cam = R[i] @ b
            if abs(b_cam[2]) > max_forward_frac * dist:
                continue
            if rotation_angle_deg(R[j] @ R[i].T) > max_rot_deg:
                continue
            err = abs(dist / depths[i] - target_ratio)
            if err < best_err:
                best, best_err = j, err
        if best is not None and best_err < 0.5 * target_ratio:
            pairs.append((i, best))
    log.info("%d frames paired (of %d registered)", len(pairs), len(C))
    return pairs


def rectify_pair(K, dist, size, Ri, ti, Rj, tj):
    """Stereo-rectify frames i and j: remap grids, rectified intrinsics, baseline, the left camera's pose and which
    frame is the left image (the one with the smaller rectified x)."""
    W, H = size
    R_rel = Rj @ Ri.T
    t_rel = tj - R_rel @ ti
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K, dist, K, dist, (W, H), R_rel, t_rel,
                                                      flags=cv2.CALIB_ZERO_DISPARITY, alpha=1.0, newImageSize=(W, H))
    K_new = P1[:, :3].copy()
    Ci = -Ri.T @ ti
    Cj = -Rj.T @ tj
    cj_rect = R1 @ Ri @ (Cj - Ci)
    baseline = float(abs(cj_rect[0]))
    if abs(cj_rect[1]) > 0.05 * baseline or abs(cj_rect[2]) > 0.05 * baseline:
        log.debug("rectification residual: %s", cj_rect)
    left_is_i = cj_rect[0] > 0
    map_i = cv2.initUndistortRectifyMap(K, dist, R1, P1, (W, H), cv2.CV_32FC1)
    map_j = cv2.initUndistortRectifyMap(K, dist, R2, P2, (W, H), cv2.CV_32FC1)
    if left_is_i:
        R_wl = R1 @ Ri
        C_l = Ci
        maps = (map_i, map_j)
    else:
        R_wl = R2 @ Rj
        C_l = Cj
        maps = (map_j, map_i)
    return {"maps": maps, "K": K_new, "baseline": baseline, "R_wl": R_wl, "C_l": C_l, "left_is_i": bool(left_is_i),
            "residual": cj_rect.tolist()}


def write_pairs(row: str, model: dict, pairs: list, force=False, res_scale: float = config.STEREO_SCALE) -> Path:
    """Rectified images, validity masks and metadata of every pair, and the manifest for ``fs_infer``. The pairs use the
    source frames at ``res_scale`` times the working size, with the working-size geometry scaled."""
    rd = config.row_dir(row)
    frames = rd / "frames_half"
    stereo_dir = rd / "stereo"
    out = stereo_dir / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    K, dist = sfm.intrinsics(model["camera"])
    size = (model["camera"]["width"], model["camera"]["height"])
    if res_scale != 1.0:
        K = K * np.array([[res_scale, 1, res_scale], [1, res_scale, res_scale], [1, 1, 1]])
        size = (int(round(size[0] * res_scale)), int(round(size[1] * res_scale)))
        frames = config.frames_of(row)
    ones = np.full((size[1], size[0]), 255, np.uint8)
    manifest = []
    for i, j in pairs:
        key = f"{Path(model['names'][i]).stem}__{Path(model['names'][j]).stem}"
        pd = out / key
        pd.mkdir(exist_ok=True)
        entry = {"left": str(pd / "left.png"), "right": str(pd / "right.png"), "disp": str(pd / "disp.npy"),
                 "vis": str(pd / "vis.jpg"), "key": key}
        manifest.append(entry)
        if (pd / "meta.json").exists() and not force:
            continue
        rect = rectify_pair(K, dist, size, model["R"][i], model["t"][i], model["R"][j], model["t"][j])
        def _read(name):
            f = frames / name
            if not f.exists():
                f = frames / (Path(name).stem + ".png")
            img = cv2.imread(str(f))
            if img.shape[1] != size[0] or img.shape[0] != size[1]:
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            return img
        img_i = _read(model["names"][i])
        img_j = _read(model["names"][j])
        imgs = (img_i, img_j) if rect["left_is_i"] else (img_j, img_i)
        left = cv2.remap(imgs[0], *rect["maps"][0], cv2.INTER_LINEAR)
        right = cv2.remap(imgs[1], *rect["maps"][1], cv2.INTER_LINEAR)
        valid = cv2.remap(ones, *rect["maps"][0], cv2.INTER_NEAREST)
        cv2.imwrite(str(pd / "left.png"), left)
        cv2.imwrite(str(pd / "right.png"), right)
        cv2.imwrite(str(pd / "valid.png"), valid)
        meta = {"frame_i": model["names"][i], "frame_j": model["names"][j], "left_frame": model["names"][i if rect["left_is_i"] else j],
                "left_index": int(i if rect["left_is_i"] else j), "K": rect["K"].tolist(), "baseline_units": rect["baseline"],
                "R_wl": rect["R_wl"].tolist(), "C_l": rect["C_l"].tolist(), "residual": rect["residual"],
                "size": list(size)}
        (pd / "meta.json").write_text(json.dumps(meta, indent=1))
    (stereo_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("%s: %d rectified pairs under %s", row, len(manifest), out)
    return stereo_dir / "manifest.json"


def stereo_gpus() -> list:
    """The GPUs FoundationStereo runs on, one process each: ``ARGO_STEREO_GPUS`` (comma-separated ids), else the GPUs of
    ``CUDA_VISIBLE_DEVICES``. With neither set, one process runs on the default device."""
    ids = os.environ.get("ARGO_STEREO_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    gpus = [g.strip() for g in ids.split(",") if g.strip()]
    return gpus or [None]


def run_foundation_stereo(manifest: Path, scale: float = 1.0, iters: int = 32, overwrite: bool = False) -> None:
    """FoundationStereo over the manifest in its own environment. Existing disparities are kept unless ``overwrite``. The pairs
    still to run are split across ``stereo_gpus()``, one process per GPU."""
    script = Path(__file__).resolve().parent / "fs_infer.py"
    base = [str(config.FOUNDATION_STEREO_PYTHON), str(script), "--ckpt", str(config.FOUNDATION_STEREO_CKPT), "--scale", str(scale), "--iters", str(iters)] + (["--overwrite"] if overwrite else [])
    pairs = json.loads(Path(manifest).read_text())
    todo = [p for p in pairs if overwrite or not Path(p["disp"]).exists()]
    gpus = stereo_gpus()
    if len(gpus) <= 1 or len(todo) < 2 * len(gpus):
        cmd = base + ["--manifest", str(manifest)]
        log.info("running FoundationStereo: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        return
    shards = [todo[i::len(gpus)] for i in range(len(gpus))]
    log.info("running FoundationStereo on %d pairs across GPUs %s", len(todo), gpus)
    procs = []
    for i, (gpu, shard) in enumerate(zip(gpus, shards)):
        path = Path(manifest).with_name(f"manifest_shard{i}.json")
        path.write_text(json.dumps(shard, indent=1))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        procs.append((path, subprocess.Popen(base + ["--manifest", str(path)], env=env)))
    failed = [str(path) for path, proc in procs if proc.wait() != 0]
    for path, _ in procs:
        path.unlink(missing_ok=True)
    if failed:
        raise subprocess.CalledProcessError(1, "fs_infer.py", f"FoundationStereo failed on shards {failed}")


def run(row: str, force=False) -> Path:
    """The stage: pairs, rectification, inference. Returns the manifest."""
    model, frame = sfm.load_model(row)
    pairs = select_pairs(model)
    manifest = write_pairs(row, model, pairs, force=force)
    run_foundation_stereo(manifest, overwrite=force)
    return manifest
