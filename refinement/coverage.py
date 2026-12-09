"""Wood coverage of a frame: the fraction of each pixel above the horizon that wood covers against the sky. The tree
refinement builds its target tree masks from it, and the skeletonization tests its bridges on it.

The sky colour is local and the wood colour is the frame's. Twigs thinner than a pixel keep a fractional value. The
coverage is measured on the full-resolution frames and area-averaged to the working size.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from argo import compare, config

SKY_KERNEL_PX = 151   #: normalised-convolution window for the local sky colour (full resolution)
MIN_SKY_WEIGHT = 0.02  #: below this fraction of sky pixels in the window the frame's global sky colour is used
WOOD_MAX_V = 0.45      #: confident wood is darker than this (of 1): posts and wires are brighter
WOOD_ERODE_PX = 2      #: and lies this far inside the non-sky mask (full resolution)
DEAD_ZONE = 0.06       #: coverage below this is sky noise and reads 0


def source_frame(capture: str, frame: str) -> Path:
    """The full-resolution PNG behind a working JPEG."""
    return config.capture_frames(capture) / (Path(frame).stem + ".png")


def _local_sky(img: np.ndarray, sky: np.ndarray, k: int) -> np.ndarray:
    w = cv2.blur(sky.astype(np.float32), (k, k))
    s = cv2.blur(img * sky[..., None].astype(np.float32), (k, k)) / np.maximum(w, 1e-6)[..., None]
    glob = np.median(img[sky], axis=0) if sky.any() else np.array([200.0, 160.0, 120.0], np.float32)
    s[w < MIN_SKY_WEIGHT] = glob
    return s


def wood_coverage(img_bgr: np.ndarray, work_size: tuple | None = None) -> tuple[np.ndarray, int]:
    """Coverage in [0, 1] at ``work_size`` and the horizon row at that size (0 below the horizon)."""
    img = img_bgr.astype(np.float32)
    sky = compare.sky_mask_photo(img_bgr)
    hz = compare.horizon_row(sky)
    H, W = sky.shape
    above = np.zeros((H, W), bool)
    above[:hz] = True
    S = _local_sky(img, sky, SKY_KERNEL_PX)
    v = img.max(axis=2) / 255.0
    wood_conf = (~sky) & above & (v < WOOD_MAX_V)
    wood_conf = cv2.erode(wood_conf.astype(np.uint8), np.ones((2 * WOOD_ERODE_PX + 1,) * 2, np.uint8)) > 0
    Wd = np.median(img[wood_conf], axis=0) if wood_conf.sum() > 100 else np.array([40.0, 45.0, 50.0], np.float32)
    d = S - Wd[None, None, :]
    a = ((S - img) * d).sum(axis=2) / np.maximum((d * d).sum(axis=2), 1e-3)
    # The sky mask does not zero the coverage, because sub-pixel twigs pass the sky colour test yet carry coverage. The
    # dead zone removes the sky noise.
    a = np.clip((a - DEAD_ZONE) / (1.0 - DEAD_ZONE), 0.0, 1.0).astype(np.float32)
    a[~above] = 0.0
    if work_size is not None and (work_size[0], work_size[1]) != (W, H):
        a = cv2.resize(a, (int(work_size[0]), int(work_size[1])), interpolation=cv2.INTER_AREA)
        hz = int(round(hz * work_size[1] / H))
    return a, hz


def product_path(cam: dict) -> Path:
    return config.recon_dir(cam["capture"]) / "coverage" / f"{cam['name']}_wood.png"


def compute(cam: dict) -> np.ndarray | None:
    """Coverage at the camera's working size, cached as a PNG. ``None`` when the full-resolution frame is missing."""
    p = product_path(cam)
    src = source_frame(cam["capture"], cam["frame"])
    if config.is_fresh(p, src):             # recomputed when the input frame changed after it
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    if not src.exists():
        return None
    img = cv2.imread(str(src))
    a, _ = wood_coverage(img, tuple(cam["size"]))
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), np.round(a * 255).astype(np.uint8))
    return a


def load(cam: dict) -> np.ndarray | None:
    return compute(cam)
