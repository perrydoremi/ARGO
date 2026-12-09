"""The render against the photograph: the background errors the materials-and-lighting agent scores an attempt with
(``background_metrics``). The sky mask and the horizon row of a photograph are used through this module too.
"""

from __future__ import annotations

import numpy as np

from reconstruction.sky import horizon_row, sky_mask_photo  # noqa: F401  (also used through this module by layers, refine, skeleton)


def background_metrics(photo: np.ndarray, rgb: np.ndarray, lab: np.ndarray | None, seg: np.ndarray | None, id_to_labels: dict | None,
                       rowmask: np.ndarray | None) -> dict:
    """Sky colour error, ground colour error (8-bit levels) and horizon offset (px) of the render against the photo."""
    out = {}
    p_sky = (lab == 1) if lab is not None and lab.shape == photo.shape[:2] else sky_mask_photo(photo)
    dome = None
    if seg is not None and id_to_labels is not None:
        seg = seg if seg.ndim == 2 else seg[..., 0]
        classes = {int(k): (v.get("class", "") if isinstance(v, dict) else str(v)) for k, v in id_to_labels.items()}
        dome = np.isin(seg, [k for k, c in classes.items() if c == "BACKGROUND"])
    r_sky = dome if dome is not None and dome.shape == p_sky.shape else sky_mask_photo(rgb)
    out["bg_horizon_px"] = float(abs(horizon_row(r_sky) - horizon_row(p_sky)))
    if dome is None:
        return out
    objects = np.isin(seg, [k for k, c in classes.items() if c in ("tree", "pole", "wire")])
    diff = np.abs(photo.astype(np.float32) - rgb.astype(np.float32)).mean(axis=-1)
    m = p_sky & dome
    if m.sum() > 200:
        out["bg_sky_err"] = float(diff[m].mean())
    if lab is not None:
        g = (lab == 4) & ~dome & ~objects
        if rowmask is not None:
            g &= ~rowmask
        if g.sum() > 200:
            out["bg_ground_err"] = float(diff[g].mean())
    return out
