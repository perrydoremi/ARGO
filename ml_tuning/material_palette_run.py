#!/usr/bin/env python
"""Material Palette on one folder (an image and ``masks/<region>.png``), run inside its own environment from its checkout.
The steps are crops, concept inversion and texture generation. The generation is then matched to the photographed region
(the region's mean colour per channel and its luminance contrast) and decomposed into albedo, normal and roughness maps.

    PYTHONPATH=<MaterialPalette> python ml_tuning/material_palette_run.py <folder>
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pytorch_lightning import Trainer

import capture
import concept

LUM = np.array([0.299, 0.587, 0.114])


def match_to_region(gen_path: Path, image: Path, mask: Path, out_dir: Path) -> Path:
    """The generation shifted to the region's per-channel mean, with its luminance spread scaled to the region's (0.5 %
    tails trimmed). The generation's chroma (colour minus luminance) is carried over unscaled, so no speck gains saturation."""
    ref = np.asarray(Image.open(image).convert("RGB"), np.float32) / 255.0
    m = np.asarray(Image.open(mask).convert("L").resize((ref.shape[1], ref.shape[0]), Image.NEAREST)) > 127
    px = ref[m]
    lum = px @ LUM
    lo, hi = np.quantile(lum, [0.005, 0.995])
    px = px[(lum >= lo) & (lum <= hi)]
    x = np.asarray(Image.open(gen_path).convert("RGB"), np.float32) / 255.0
    L = x @ LUM
    k = float((px @ LUM).std() / max(L.std(), 1e-6))
    y = px.mean(axis=0) + (k * (L - L.mean()))[..., None] + (x - L[..., None] - (x.reshape(-1, 3).mean(axis=0) - L.mean()))
    out_dir.mkdir(exist_ok=True)
    out = out_dir / gen_path.name
    Image.fromarray((np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
    return out


def main(path: Path) -> None:
    regions = concept.crop(path)
    image = next(x for x in path.iterdir() if x.is_file() and x.suffix.lower() in (".png", ".jpg", ".jpeg"))
    for region in regions.iterdir():
        lora = concept.invert(region)
        gen = concept.infer(lora, renorm=False)
        match_to_region(Path(gen), image, path / "masks" / f"{region.name}.png", Path(gen).parent.parent / "out_renorm")
    data = capture.get_data(predict_dir=path, predict_ds="sd")
    module = capture.get_inference_module(pt="model.ckpt")
    Trainer(default_root_dir=path, accelerator="gpu", devices=1, precision=16).predict(module, data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
