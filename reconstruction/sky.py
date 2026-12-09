"""The sky in a photograph, by colour: the mask and the horizon row. Fusion leaves the sky pixels out (FoundationStereo
gives the textureless sky mid-range disparities), and the later stages read the same mask through ``argo.compare``."""

from __future__ import annotations

import cv2
import numpy as np


def sky_mask_photo(img_bgr: np.ndarray) -> np.ndarray:
    """Blue and bright pixels, without isolated ones: the clear winter sky of the captures."""
    b, g, r = [img_bgr[..., k].astype(int) for k in range(3)]
    sky = (b > r + 25) & (b > g + 5) & (b > 110)
    return cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def horizon_row(sky: np.ndarray, window: int = 25) -> int:
    """Last row of the sky that hangs from the top of the image, where over ``window`` rows it covers 5 % of the width.
    Snow is as blue and bright as the sky, and it lies below the rows where the sky ends. The middle row when there is
    no sky."""
    raw = sky.mean(axis=1)
    frac = np.convolve(raw, np.ones(window) / window, "same")
    rows = np.flatnonzero(frac > 0.05)
    if not len(rows):
        return sky.shape[0] // 2
    ended = np.flatnonzero(frac[rows[0]:] <= 0.05)
    end = rows[0] + ended[0] if len(ended) else sky.shape[0]
    return int(np.flatnonzero(raw[:end] > 0.05).max())

