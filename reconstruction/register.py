"""The frames the SfM skipped (``FRAME_STEP``), localised in its model so that every frame has a camera pose.

Their features go into the SfM database of ``sfm.py`` and are matched to their neighbours in the sequence. COLMAP's
``image_registrator`` then localises them against the fixed sparse model. It runs no bundle adjustment, so the
registered poses do not move. A frame that cannot be localised takes the pose interpolated between its neighbours.
Frames outside the kept walk (``sfm.forward_pass``) are taken too.

Writes ``frames_eval/`` (the skipped frames at the working size) and ``sfm/all_frames.npz`` (``names``, ``R``, ``t``,
``C`` in the SfM frame, ``source`` = ``registered`` or ``interpolated``). Only ``render`` reads these poses, as cameras
of kind ``frame_eval`` (``argo.cameras.cameras_in_scene``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, sfm

log = logging.getLogger("reconstruction.register")

EVAL_DIR = "frames_eval"
OVERLAP = 10          #: sequential-matching window over the interleaved sequence (every frame), in frames


def frame_number(name: str) -> int:
    """``frame_00042.jpg`` -> 42."""
    m = re.search(r"(\d+)", Path(name).stem)
    if not m:
        raise ValueError(f"no frame number in {name!r}")
    return int(m.group(1))


def skipped_frames(all_files: list, registered: list) -> list:
    """The source frames (paths) the kept model has no camera for: the frames between the registered ones and any
    outside the kept walk (``sfm.forward_pass``)."""
    reg = {frame_number(n) for n in registered}
    return [f for f in all_files if frame_number(f.name) not in reg]


def prepare_eval_frames(row: str, files: list, size=config.WORK_SIZE, force=False) -> Path:
    out = config.row_dir(row) / EVAL_DIR
    out.mkdir(exist_ok=True)
    n = 0
    for f in files:
        dst = out / (f.stem + ".jpg")
        if not force and config.is_fresh(dst, f):
            continue
        Image.open(f).convert("RGB").resize(size, Image.LANCZOS).save(dst, quality=95)
        n += 1
    log.info("%s: %d skipped frames under %s (%d new)", row, len(files), out, n)
    return out


def _quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def _rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(R0: np.ndarray, R1: np.ndarray, a: float) -> np.ndarray:
    q0, q1 = _quat(R0), _quat(R1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = np.clip(np.dot(q0, q1), -1.0, 1.0)
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return _rot(q / np.linalg.norm(q))


def interpolate_poses(numbers: np.ndarray, R: np.ndarray, C: np.ndarray, missing: list) -> tuple:
    """Poses for the frame numbers ``missing`` between their nearest neighbours in the posed sequence.
    The centre is interpolated linearly and the rotation by slerp. Returns ``(R, C)`` arrays in the order of ``missing``."""
    order = np.argsort(numbers)
    numbers, R, C = numbers[order], R[order], C[order]
    Rs, Cs = [], []
    for n in missing:
        j = int(np.searchsorted(numbers, n))
        i0, i1 = max(j - 1, 0), min(j, len(numbers) - 1)
        if i0 == i1:
            Rs.append(R[i0]); Cs.append(C[i0]); continue
        a = (n - numbers[i0]) / (numbers[i1] - numbers[i0])
        Rs.append(slerp(R[i0], R[i1], a)); Cs.append((1 - a) * C[i0] + a * C[i1])
    return np.stack(Rs), np.stack(Cs)


def run(row: str, force: bool = False) -> dict:
    """The stage. Returns a summary (frames skipped, registered, interpolated)."""
    sfm_dir = config.row_dir(row) / "sfm"
    out_path = sfm_dir / "all_frames.npz"
    if out_path.exists() and not force:
        z = np.load(out_path, allow_pickle=True)
        log.info("%s: all-frame poses exist at %s (%d frames)", row, out_path, len(z["names"]))
        return json.loads(str(z["summary"]))
    model, frame = sfm.load_model(row)
    work = sfm_dir / "colmap"
    db, sparse0 = work / "db.db", work / "sparse" / "0"
    if not db.exists() or not (sparse0 / "images.bin").exists():
        raise FileNotFoundError(f"{row}: no COLMAP database and sparse model under {work}; rerun the sfm stage with --force")
    files = sorted(config.frames_of(row).glob("frame_*.png"))
    skipped = skipped_frames(files, model["names"])
    if not skipped:
        log.info("%s: every frame inside the walk pass is registered; nothing to localise", row)
    eval_dir = prepare_eval_frames(row, skipped, force=force)
    C = str(config.COLMAP_BIN)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    logf = open(sfm_dir / "register.log", "w")

    def colmap(args):
        log.info("colmap %s", args[0])
        subprocess.run([C] + args, check=True, stdout=logf, stderr=subprocess.STDOUT, env=env)

    all_dir = work / "sparse" / "all"
    if all_dir.exists():
        shutil.rmtree(all_dir)
    all_dir.mkdir(parents=True)
    if skipped:
        colmap(["feature_extractor", "--database_path", str(db), "--image_path", str(eval_dir),
                "--ImageReader.single_camera", "1", "--ImageReader.existing_camera_id", "1",
                "--SiftExtraction.max_image_size", "1000", "--SiftExtraction.max_num_features", "8192"] + sfm.repeatable("feature_extractor"))
        colmap(["sequential_matcher", "--database_path", str(db), "--SequentialMatching.overlap", str(OVERLAP),
                "--SequentialMatching.quadratic_overlap", "0", "--SequentialMatching.loop_detection", "0"] + sfm.repeatable("sequential_matcher"))
        colmap(["image_registrator", "--database_path", str(db), "--input_path", str(sparse0), "--output_path", str(all_dir),
                "--Mapper.abs_pose_min_num_inliers", "15"] + sfm.repeatable("image_registrator"))
    else:
        for f in sparse0.iterdir():
            shutil.copy(f, all_dir / f.name)
    colmap(["model_converter", "--input_path", str(all_dir), "--output_path", str(all_dir), "--output_type", "TXT"])
    logf.close()
    full = sfm.read_colmap_text(all_dir)
    # the registered frames must not have moved: the registrator runs no bundle adjustment
    idx = {n: i for i, n in enumerate(full["names"])}
    moved = [float(np.linalg.norm(full["C"][idx[n]] - model["C"][i])) for i, n in enumerate(model["names"]) if n in idx]
    if moved and max(moved) > 1e-6:
        log.warning("%s: registered cameras moved by up to %.2e units in the registrator's model", row, max(moved))
    registered = {n for n in model["names"]}
    want = [f.stem + ".jpg" for f in skipped]
    names, R, t, Csrc, source = [], [], [], [], []
    missing = []
    for n in want:
        if n in idx and n not in registered:
            i = idx[n]
            names.append(n); R.append(full["R"][i]); t.append(full["t"][i]); Csrc.append(full["C"][i]); source.append("registered")
        else:
            missing.append(n)
    if missing:
        nums = np.array([frame_number(n) for n in model["names"]] + [frame_number(n) for n in names])
        Rall = np.concatenate([model["R"], np.stack(R)]) if R else model["R"]
        Call = np.concatenate([model["C"], np.stack(Csrc)]) if Csrc else model["C"]
        Ri, Ci = interpolate_poses(nums, Rall, Call, [frame_number(n) for n in missing])
        for n, r, c in zip(missing, Ri, Ci):
            names.append(n); R.append(r); t.append(-r @ c); Csrc.append(c); source.append("interpolated")
    summary = {"row": row, "frames_on_disk": len(files), "frames_registered_sfm": len(model["names"]), "frames_skipped": len(skipped),
               "localised": int(sum(s == "registered" for s in source)), "interpolated": missing, "overlap": OVERLAP}
    order = np.argsort([frame_number(n) for n in names]) if names else np.array([], int)
    with open(out_path.with_suffix(".npz.tmp"), "wb") as f:
        np.savez_compressed(f, names=np.array(names, dtype=object)[order] if names else np.array([], dtype=object),
                            R=np.stack(R)[order] if R else np.zeros((0, 3, 3)), t=np.stack(t)[order] if t else np.zeros((0, 3)),
                            C=np.stack(Csrc)[order] if Csrc else np.zeros((0, 3)), source=np.array(source, dtype=object)[order] if source else np.array([], dtype=object),
                            summary=json.dumps(summary))
    os.replace(out_path.with_suffix(".npz.tmp"), out_path)
    log.info("%s: %d skipped frames: %d localised, %d interpolated (%s)", row, len(skipped), summary["localised"], len(missing),
             ", ".join(missing[:8]) + ("..." if len(missing) > 8 else ""))
    return summary


def load(row: str) -> dict | None:
    """``all_frames.npz`` as a dict, or None when the stage has not run."""
    p = config.row_dir(row) / "sfm" / "all_frames.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return {"names": [str(n) for n in z["names"]], "R": z["R"], "t": z["t"], "C": z["C"], "source": [str(s) for s in z["source"]],
            "summary": json.loads(str(z["summary"]))}
