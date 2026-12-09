"""SfM: the camera poses and the shared intrinsics of a frame sequence along a row.

COLMAP sequential SfM runs on every ``FRAME_STEP``-th frame at the working size, and one walk along the row is kept.
The model is expressed in a row frame: origin at the first camera on the ground plane, +x along the row, +y towards
the row, +z up. It stays in SfM units until the foreground agent sets the metric scale.

Writes ``sfm/model.npz``, ``sfm/frame.json`` and ``sfm/colmap.log``. COLMAP's database and sparse model stay under
``sfm/colmap/`` for ``register.py`` (the skipped frames).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from argo.env import setting

from . import config
from .geometry import fit_plane_ransac, qvec_to_rotmat, unit

log = logging.getLogger("reconstruction.sfm")


def prepare_frames(row: str, step: int = config.FRAME_STEP, size=config.WORK_SIZE, force=False) -> Path:
    """Every ``step``-th source frame at the working size, as JPEG (alpha dropped)."""
    src = config.frames_of(row)
    out = config.row_dir(row) / "frames_half"
    out.mkdir(exist_ok=True)
    files = sorted(src.glob("frame_*.png"))
    if not files:
        raise FileNotFoundError(f"no frames under {src}")
    n = 0
    for i, f in enumerate(files):
        if i % step:
            continue
        dst = out / (f.stem + ".jpg")
        if not force and config.is_fresh(dst, f):        # a source frame newer than its working copy is prepared again
            continue
        Image.open(f).convert("RGB").resize(size, Image.LANCZOS).save(dst, quality=95)
        n += 1
    log.info("%s: %d frames prepared under %s (%d new)", row, len(list(out.glob('*.jpg'))), out, n)
    return out


def repeatable(command: str) -> list:
    """The extra options of a COLMAP ``command``. By default there are none: the features are extracted on the GPU and
    the mapper uses every thread, so the poses differ slightly between runs. With ``ARGO_SFM_SEED`` set to a number, the
    same frames give the same model on every run. The features are then computed on the CPU, because the GPU's differ
    on a frame or two between runs, and one thread is used where the threads' order changes the result."""
    seed = setting("ARGO_SFM_SEED")
    if seed is None:
        return []
    if not seed.isdigit():
        raise ValueError(f"ARGO_SFM_SEED={seed!r}: expected a whole number, e.g. 3407")
    options = ["--default_random_seed", seed]
    if command == "feature_extractor":
        options += ["--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", "1"]
    elif command == "sequential_matcher":
        options += ["--TwoViewGeometry.random_seed", seed]
    elif command in ("mapper", "image_registrator"):
        options += ["--Mapper.random_seed", seed, "--Mapper.num_threads", "1"]
    return options


def run_colmap(row: str, work: Path, overlap: int = 15) -> Path:
    """COLMAP sequential SfM over ``frames_half`` in ``work`` (database, sparse models). Returns the ``sparse/0`` directory."""
    rd = config.row_dir(row)
    frames = rd / "frames_half"
    sfm = rd / "sfm"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    model = work / "sparse" / "0"
    db = work / "db.db"
    C = str(config.COLMAP_BIN)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    logf = open(sfm / "colmap.log", "w")

    def run(args):
        log.info("colmap %s", " ".join(args[:1]))
        subprocess.run([C] + args, check=True, stdout=logf, stderr=subprocess.STDOUT, env=env)

    run(["feature_extractor", "--database_path", str(db), "--image_path", str(frames),
         "--ImageReader.single_camera", "1", "--ImageReader.camera_model", config.CAMERA_MODEL,
         "--SiftExtraction.max_image_size", "1000", "--SiftExtraction.max_num_features", "8192"] + repeatable("feature_extractor"))
    run(["sequential_matcher", "--database_path", str(db), "--SequentialMatching.overlap", str(overlap),
         "--SequentialMatching.quadratic_overlap", "1", "--SequentialMatching.loop_detection", "0"] + repeatable("sequential_matcher"))
    (work / "sparse").mkdir(exist_ok=True)
    run(["mapper", "--database_path", str(db), "--image_path", str(frames), "--output_path", str(work / "sparse"),
         "--Mapper.ba_refine_principal_point", "0", "--Mapper.init_min_tri_angle", "4",
         "--Mapper.abs_pose_min_num_inliers", "15"] + repeatable("mapper"))
    models = sorted((work / "sparse").iterdir(), key=lambda p: (p / "images.bin").stat().st_size if (p / "images.bin").exists() else 0, reverse=True)
    if models and models[0].name != "0":
        tmp = work / "sparse" / "_largest"
        models[0].rename(tmp)
        if model.exists():
            model.rename(work / "sparse" / "_small")
        tmp.rename(model)
    run(["model_converter", "--input_path", str(model), "--output_path", str(model), "--output_type", "TXT"])
    logf.close()
    return model


def walk_segments(t: np.ndarray, jump_frac: float = 0.1, min_len: int = 20, smooth: int = 15) -> list:
    """[(start, end)] runs of frames walking one way along ``t``. A run ends at a jump or a reversal of travel."""
    n = len(t)
    rng = float(t.max() - t.min())
    dt = np.diff(t)
    cuts = {0, n}
    for i in np.flatnonzero(np.abs(dt) > jump_frac * rng):
        cuts.add(int(i) + 1)
    v = np.convolve(dt, np.ones(smooth) / smooth, mode="same")
    sign = np.sign(v)
    sign[sign == 0] = 1
    i = 0
    while i < len(sign):
        j = i
        while j < len(sign) and sign[j] == sign[i]:
            j += 1
        if i > 0 and j - i >= min_len:
            cuts.add(i + 1)
        i = j
    cuts = sorted(cuts)
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= min_len]


def forward_pass(model: dict, margin: int = 3) -> dict:
    """The model restricted to one walk along the row: the first pass covering at least 80 % of the longest."""
    C = model["C"]
    if len(C) < 40:
        return model
    d = C - C[0]
    _, _, vt = np.linalg.svd(d - d.mean(axis=0), full_matrices=False)
    t = d @ vt[0]
    segments = walk_segments(t)
    if len(segments) <= 1:
        return model
    spans = [abs(t[b - 1] - t[a]) for a, b in segments]
    best = next(k for k, sp in enumerate(spans) if sp >= 0.8 * max(spans))
    a, b = segments[best]
    b = max(a + 20, b - margin)
    log.info("%d passes along the row (spans %s units); keeping pass %d: frames %d-%d of %d",
             len(segments), np.round(spans, 2).tolist(), best + 1, a, b - 1, len(C))
    out = dict(model)
    out["names"] = list(model["names"][a:b])
    for k in ("R", "t", "C"):
        out[k] = model[k][a:b]
    tracks, seen = [], np.zeros(len(model["points"]), bool)
    for n, tr in enumerate(model["tracks"]):
        kept = tr[(tr >= a) & (tr < b)] - a
        tracks.append(kept.astype(np.int32))
        seen[n] = len(kept) > 0
    out["tracks"] = [tr for tr, s_ in zip(tracks, seen) if s_]
    out["points"], out["colors"], out["errors"] = model["points"][seen], model["colors"][seen], model["errors"][seen]
    return out


def read_colmap_text(model_dir: Path) -> dict:
    """The COLMAP text model: ``camera``, ``names``, ``R`` (world -> camera), ``t``, ``C``, ``points``,
    ``colors``, ``errors``, ``tracks`` (image indices per point)."""
    model_dir = Path(model_dir)
    cameras = {}
    for line in (model_dir / "cameras.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cameras[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]),
                              "params": [float(v) for v in p[4:]]}
    if len(cameras) != 1:
        log.warning("expected one shared camera, found %d", len(cameras))
    camera = cameras[min(cameras)]

    images = []
    lines = [l for l in (model_dir / "images.txt").read_text().splitlines() if not l.startswith("#")]
    for k in range(0, len(lines) - 1, 2):
        p = lines[k].split()
        if len(p) < 10:
            continue
        images.append((int(p[0]), [float(v) for v in p[1:5]], [float(v) for v in p[5:8]], p[9]))
    images.sort(key=lambda im: im[3])
    id_to_index = {im[0]: i for i, im in enumerate(images)}
    names = [im[3] for im in images]
    R = np.stack([qvec_to_rotmat(im[1]) for im in images])
    t = np.array([im[2] for im in images])
    C = np.einsum("nji,nj->ni", R, -t)

    pts, cols, errs, tracks = [], [], [], []
    for line in (model_dir / "points3D.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        pts.append([float(v) for v in p[1:4]])
        cols.append([int(v) for v in p[4:7]])
        errs.append(float(p[7]))
        tr = [int(v) for v in p[8::2]]
        tracks.append(np.array([id_to_index[i] for i in tr if i in id_to_index], dtype=np.int32))
    return {"camera": camera, "names": names,
            "R": R, "t": t, "C": C, "points": np.array(pts), "colors": np.array(cols, dtype=np.uint8),
            "errors": np.array(errs), "tracks": tracks}


def intrinsics(camera: dict):
    """(K, dist) of a COLMAP camera: OPENCV, PINHOLE, SIMPLE_RADIAL or SIMPLE_PINHOLE."""
    p = camera["params"]
    m = camera["model"]
    if m == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
        dist = np.array([k1, k2, p1, p2])
    elif m == "PINHOLE":
        fx, fy, cx, cy = p
        dist = np.zeros(4)
    elif m == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p
        fx = fy = f
        dist = np.array([k1, 0, 0, 0])
    elif m == "SIMPLE_PINHOLE":
        f, cx, cy = p
        fx = fy = f
        dist = np.zeros(4)
    else:
        raise ValueError(f"unsupported camera model {m}")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    return K, dist


def trajectory_bow(C: np.ndarray) -> float:
    """Sag of the camera path as a fraction of its length (a parabola through its principal components)."""
    if len(C) < 20:
        return 0.0
    _, _, vt = np.linalg.svd(C - C.mean(axis=0), full_matrices=False)
    Q = (C - C.mean(axis=0)) @ vt.T
    L = float(np.ptp(Q[:, 0]))
    if L <= 0:
        return 0.0
    a = np.polyfit(Q[:, 0], Q[:, 1], 2)[0]
    return float(abs(a) * (L / 2) ** 2 / L)


GROUND_PEELS = 4             #: the ground plane is looked for at most this many layers down
GROUND_UNDER_SHARE = 0.05    #: a plane is not the ground when at least this share of the fitted points lies under it ...
GROUND_UNDER_POINTS = 100    #: ... and at least this many of them


def estimate_row_frame(model: dict) -> dict:
    """The row frame from the sparse model, with ``x_row = R @ x_sfm + t``. The ground plane comes from RANSAC with the
    cameras' down axis as hint. The viewing direction and the trajectory give the in-plane axes."""
    R, C, pts = model["R"], model["C"], model["points"]
    down = unit(R[:, 1, :].mean(axis=0))     # rows of R: the camera x, y (down), z (forward) axes
    forward = R[:, 2, :].mean(axis=0)
    dists = []                               # scene scale proxy: median camera-to-point distance
    for i in range(0, len(C), max(1, len(C) // 50)):
        d = np.linalg.norm(pts - C[i], axis=1)
        dists.append(np.median(d))
    scale_proxy = float(np.median(dists))
    good = model["errors"] < np.percentile(model["errors"], 90)
    cand = pts[good]
    threshold = 0.01 * scale_proxy
    # The ground is the lowest plane of the scene, and the best-supported plane may be a layer of branches. While a
    # share of the points lies under the plane found, fit again among those.
    for _ in range(GROUND_PEELS):
        normal, d, inl = fit_plane_ransac(cand, threshold=threshold, iterations=600, normal_hint=-down, max_tilt_deg=30.0)
        under = cand @ normal + d < -3 * threshold
        if under.sum() < max(GROUND_UNDER_SHARE * len(cand), GROUND_UNDER_POINTS):
            break
        cand = cand[under]
    up = unit(normal)
    heights = C @ up + d
    if np.median(heights) < 0:
        up, d, heights = -up, -d, -heights
    # a bent model puts the plane through the cameras: fail here rather than fuse an empty cloud
    bow = trajectory_bow(C)
    h_med = float(np.median(heights))
    log.info("row frame: camera height %.3f units (%.3f of the scene scale proxy), trajectory bow %.1f %% of its length",
             h_med, h_med / scale_proxy, 100 * bow)
    if bow > 0.05:
        log.warning("trajectory bow %.1f %% of the row length: the SfM model is bent", 100 * bow)
    if not 0.05 * scale_proxy < h_med < 0.4 * scale_proxy:
        raise RuntimeError(f"row frame implausible: camera height {h_med:.3f} units is {h_med / scale_proxy:.3f} of the scene "
                           f"scale proxy (expected 0.05 to 0.4) with a trajectory bow of {100 * bow:.1f} %; the SfM model is bent "
                           f"or the ground fit failed")
    fwd_h = unit(forward - np.dot(forward, up) * up)
    ey = fwd_h
    ex = unit(np.cross(ey, up))
    ez = up
    Rrow = np.stack([ex, ey, ez])
    origin = C[0] - heights[0] * up
    t = -Rrow @ origin
    traj = (C - C[0]) @ ex
    walk_sign = 1.0 if traj[-1] >= traj[0] else -1.0
    return {"R": Rrow.tolist(), "t": t.tolist(), "camera_height_units": h_med,
            "ground_inliers": int(inl.sum()), "scale_proxy_units": scale_proxy, "trajectory_bow_frac": bow,
            "walk_sign": walk_sign, "scale_m_per_unit": None}


def save_model(row: str, model: dict, frame: dict) -> None:
    """Write ``sfm/frame.json`` and then ``model.npz`` (through a temporary file, so an existing ``model.npz`` means
    both are complete)."""
    sfm = config.row_dir(row) / "sfm"
    tmp = sfm / "frame.json.tmp"
    tmp.write_text(json.dumps(frame, indent=2))
    os.replace(tmp, sfm / "frame.json")
    tmp = sfm / "model.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, names=np.array(model["names"]), R=model["R"], t=model["t"], C=model["C"],
                            points=model["points"], colors=model["colors"], errors=model["errors"],
                            tracks=np.array(model["tracks"], dtype=object), camera=json.dumps(model["camera"]))
    os.replace(tmp, sfm / "model.npz")


def load_model(row: str) -> tuple[dict, dict]:
    """(model, frame) from ``sfm/``."""
    sfm = config.row_dir(row) / "sfm"
    z = np.load(sfm / "model.npz", allow_pickle=True)
    model = {k: z[k] for k in ("R", "t", "C", "points", "colors", "errors")}
    model["names"] = [str(n) for n in z["names"]]
    model["tracks"] = list(z["tracks"])
    model["camera"] = json.loads(str(z["camera"]))
    frame = json.loads((sfm / "frame.json").read_text())
    return model, frame


def row_transform(frame: dict) -> np.ndarray:
    """4x4 transform sfm -> row frame, in metres when the scale is known."""
    R = np.array(frame["R"])
    t = np.array(frame["t"])
    s = frame.get("scale_m_per_unit") or 1.0
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = s * t
    return T


def run(row: str, force=False) -> dict:
    """The stage: frames, COLMAP, one pass, row frame. Returns the frame."""
    prepare_frames(row)
    sfm = config.row_dir(row) / "sfm"
    if (sfm / "model.npz").exists() and (sfm / "frame.json").exists() and not force:
        log.info("%s: sfm model exists at %s", row, sfm / "model.npz")
        return json.loads((sfm / "frame.json").read_text())
    sfm.mkdir(exist_ok=True)
    for old in ("model.npz", "frame.json"):     # an interrupted rerun must not leave an old file beside a new one
        (sfm / old).unlink(missing_ok=True)
    work = sfm / "colmap"
    model = read_colmap_text(run_colmap(row, work))
    n_frames = len(list((config.row_dir(row) / "frames_half").glob("*.jpg")))
    log.info("%s: %d/%d frames registered, %d points, camera %s %s", row, len(model["names"]), n_frames,
             len(model["points"]), model["camera"]["model"], np.round(model["camera"]["params"], 3))
    model = forward_pass(model)
    frame = estimate_row_frame(model)
    log.info("%s: camera height %.3f units, ground inliers %d, walk sign %+d", row,
             frame["camera_height_units"], frame["ground_inliers"], int(frame["walk_sign"]))
    save_model(row, model, frame)
    # the database and the sparse model stay under sfm/colmap/ for ``register.py``
    (work / "db.db-shm").unlink(missing_ok=True)
    (work / "db.db-wal").unlink(missing_ok=True)
    return frame
