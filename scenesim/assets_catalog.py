"""The scene assets: the trellis post (``asset/usd/pole-argo``: a cylinder with a Poly Haven texture, CC0).
The plain scene's ground and light are Isaac Sim's defaults (``scene_builder.build_environment``), not assets."""

from __future__ import annotations

from pathlib import Path

from . import crops

POLE_DIR = Path(__file__).resolve().parents[1] / "asset" / "usd" / "pole-argo"
POLE_USD = str(POLE_DIR / "pole-argo.usdc")
POLE_TEXTURES = str(POLE_DIR / "textures")
POLE_ALBEDO, POLE_NORMAL = "pole-argo_diff_2k.jpg", "pole-argo_nor_gl_2k.jpg"


def build_env_assets(trees_root: str, bark: dict | None = None) -> dict:
    """The ``env_assets`` block of a scene: the plants (their folder ``trees_root``), the posts and the bark."""
    bark_cfg = dict(bark or {})
    crop = crops.get("apple")
    return {
        "plants": {"crop": crop.name, "root_default": trees_root},
        "poles": {"usd_default": POLE_USD, "textures_dir": POLE_TEXTURES, "albedo": POLE_ALBEDO,
                  "normal": POLE_NORMAL, "material_path": "/World/Looks/PoleMaterial",
                  "height_m": float(crop.post_height_m), "diameter_m": float(crop.post_diameter_m)},
        "bark": bark_cfg,
    }
