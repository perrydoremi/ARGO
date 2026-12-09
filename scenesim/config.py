"""Loads ``scenesim/config.json``: the Isaac service address, the assets root and the physics check's thresholds.
``SCENESIM_ISAAC=0`` disables the bridge of ``scene_physics_check.py``'s command line. The pipeline's switch is
``ARGO_ISAAC_SERVICE`` (``argo.isaac``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _env_flag(name: str):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    value = value.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{name}={value!r}: expected one of {_TRUE + _FALSE}")


def load_config() -> dict:
    with open(Path(__file__).resolve().parent / "config.json") as f:
        cfg = json.load(f)
    cfg["_root"] = str(project_root())
    isaac = _env_flag("SCENESIM_ISAAC")
    if isaac is not None:
        cfg.setdefault("isaac", {})["enabled"] = isaac
    return cfg


def assets_root(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return (Path(cfg["_root"]) / cfg["paths"]["assets_root"]).resolve()
