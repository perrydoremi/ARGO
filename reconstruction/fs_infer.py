#!/usr/bin/env python
"""Batch FoundationStereo inference on the stereo pairs.

    python reconstruction/fs_infer.py --manifest pairs.json [--ckpt ...] [--scale 1] [--iters 32]

Reads a manifest ``[{"left", "right", "disp", "vis"}, ...]`` and writes one float32 ``.npy`` left-disparity map per
pair (NaN where the right pixel falls outside the image). It runs in its own environment
(``.envs/foundation_stereo``) and must not import the rest of the project. Model loading and inference follow
``scripts/run_demo.py`` of FoundationStereo.
"""
import argparse
import json
import logging
import os
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

FS_ROOT = os.environ.get("ARGO_FOUNDATION_STEREO", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "FoundationStereo"))
sys.path.insert(0, FS_ROOT)
from omegaconf import OmegaConf  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402
from core.foundation_stereo import FoundationStereo  # noqa: E402
from Utils import vis_disparity  # noqa: E402


def load_model(ckpt_path: str, args):
    cfg = OmegaConf.load(f"{os.path.dirname(ckpt_path)}/cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    for k, v in vars(args).items():
        cfg[k] = v
    model = FoundationStereo(OmegaConf.create(cfg))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", default=f"{FS_ROOT}/pretrained_models/23-51-11/model_best_bp2.pth")
    ap.add_argument("--scale", type=float, default=1.0, help="downscale factor applied before inference (<=1)")
    ap.add_argument("--iters", type=int, default=32, dest="valid_iters")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.autograd.set_grad_enabled(False)

    pairs = json.load(open(args.manifest))
    todo = [p for p in pairs if args.overwrite or not os.path.exists(p["disp"])]
    logging.info(f"{len(pairs)} pairs in manifest, {len(todo)} to run")
    if not todo:
        return
    model = load_model(args.ckpt, args)
    t_all = time.time()
    for n, p in enumerate(todo):
        img0 = imageio.imread(p["left"])[..., :3]
        img1 = imageio.imread(p["right"])[..., :3]
        if args.scale < 1:
            img0 = cv2.resize(img0, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            img1 = cv2.resize(img1, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        H, W = img0.shape[:2]
        t0 = torch.as_tensor(img0).cuda().float()[None].permute(0, 3, 1, 2)
        t1 = torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2)
        padder = InputPadder(t0.shape, divis_by=32, force_square=False)
        t0, t1 = padder.pad(t0, t1)
        with torch.cuda.amp.autocast(True):
            disp = model.forward(t0, t1, iters=args.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float()).cpu().numpy().reshape(H, W)
        if args.scale < 1:  # back to the manifest resolution
            disp = cv2.resize(disp, None, fx=1 / args.scale, fy=1 / args.scale, interpolation=cv2.INTER_LINEAR) / args.scale
            H, W = disp.shape
        xx = np.arange(W)[None, :].repeat(H, 0)
        disp[(xx - disp) < 0] = np.nan  # no counterpart in the right image
        os.makedirs(os.path.dirname(p["disp"]), exist_ok=True)
        np.save(p["disp"], disp.astype(np.float32))
        if p.get("vis"):
            d = np.nan_to_num(disp, nan=0.0)
            vis = vis_disparity(d)
            left_vis = imageio.imread(p["left"])[..., :3]
            if left_vis.shape[:2] != vis.shape[:2]:
                left_vis = cv2.resize(left_vis, (vis.shape[1], vis.shape[0]))
            imageio.imwrite(p["vis"], np.concatenate([left_vis, vis], axis=1))
        if n % 10 == 0:
            logging.info(f"[{n + 1}/{len(todo)}] {os.path.basename(p['left'])} {W}x{H} "
                         f"{(time.time() - t_all) / (n + 1):.2f}s/pair")
    logging.info(f"done: {len(todo)} pairs in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
