"""Paths, interpreters and the constants of the filmed block.

The inputs (image folders) are listed in ``inputs.toml`` at the project root.

The backends live under the project root, where ``scripts/install.sh`` puts them (``.venv``, ``.envs/``, ``third_party/``).
Environment overrides: ``ARGO_INPUTS``, ``ARGO_OUTPUTS``, ``ARGO_COLMAP``,
``ARGO_FOUNDATION_STEREO``, ``ARGO_FS_PYTHON``, ``ARGO_MATPAL``, ``ARGO_MATPAL_PYTHON``. The Isaac
launchers read ``ARGO_ISAAC_PYTHON`` (the pip install) or ``ISAAC_SIM_PATH`` (a standalone Isaac Sim). ``ARGO_GPUS``
names the GPUs every stage runs on (``argo.gpus``).
"""

from __future__ import annotations

import os
import re
import sys
import tomllib
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = _env_path("ARGO_OUTPUTS", str(PROJECT_ROOT / "outputs"))

#: Material Palette's checkout and interpreter (``scripts/install.sh``). COLMAP and FoundationStereo are resolved in
#: ``reconstruction/config.py``. The launchers in ``scripts/`` resolve Isaac Sim's interpreter (``ARGO_ISAAC_PYTHON``).
ENVS = PROJECT_ROOT / ".envs"
THIRD_PARTY = PROJECT_ROOT / "third_party"
MATPAL_ROOT = _env_path("ARGO_MATPAL", str(THIRD_PARTY / "MaterialPalette"))
MATPAL_PYTHON = _env_path("ARGO_MATPAL_PYTHON", str(ENVS / "matpal" / "bin" / "python"))
REFINE_TAG = ""   # the refinement's name (refine<tag>.json, refined<tag>_<k>). Ablations use another.
PLAIN = "plain"                     #: Isaac Sim's default ground and light: a scene standing on no background record
DEFAULT = "default"                 #: the background reasoned from the input images (``background/default.json``)
REFINE_SCENE = "t0_plain"           #: the foreground refinement's scene: the refined dormant trees on the plain ground and sky
FINAL_SCENE = "t0_default"          #: the final scene: the refined dormant trees on the default background

# USD assets drawn at the organs of a grown tree (Z up, metres). Apples are procedural.
APPLE_ASSET = None
FLOWER_ASSET = PROJECT_ROOT / "asset" / "usd" / "flower" / "flower.usdc"


# trellis: posts 2.45 m above ground (the metric reference)
from reconstruction.config import POST_HEIGHT_M, WIRE_RADIUS_M, is_fresh, newest  # noqa: E402,F401  (the trellis: one source)
POST_DIAMETER_M = 0.14      #: every post's diameter in the scenes (m)

INPUTS_FILE = _env_path("ARGO_INPUTS", str(PROJECT_ROOT / "inputs.toml"))


def load_inputs(path: Path = INPUTS_FILE) -> dict:
    """``inputs.toml``: name -> ``{"frames": absolute input folder, "capture": output (reconstruction) name,
    "post_height_m": the metric reference, "scale_m_per_unit": given scale or None}``."""
    with open(path, "rb") as f:
        spec = tomllib.load(f)
    rows = {}
    for name, r in spec.items():
        frames = Path(r["input"]).expanduser()
        rows[name] = {"frames": frames if frames.is_absolute() else (path.parent / frames).resolve(),
                      "capture": str(r.get("output", name)), "post_height_m": float(r.get("post_height_m", POST_HEIGHT_M)),
                      "scale_m_per_unit": (float(r["scale_m_per_unit"]) if r.get("scale_m_per_unit") else None)}
    return rows


ROWS = load_inputs()


def fit_capture(row: str) -> str:
    return ROWS[row]["capture"]


def row_of(capture: str) -> str:
    """The input name whose reconstruction is ``capture``."""
    return next(name for name, r in ROWS.items() if r["capture"] == capture)


def input_of(capture: str) -> dict:
    """The input record whose output (reconstruction) is ``capture``."""
    for spec in ROWS.values():
        if spec["capture"] == capture:
            return spec
    raise KeyError(f"output {capture!r} is not in {INPUTS_FILE}")


def capture_frames(capture: str) -> Path:
    """The frame folder of a capture."""
    return input_of(capture)["frames"]


def row_dir(row: str) -> Path:
    d = OUTPUTS_ROOT / row
    d.mkdir(parents=True, exist_ok=True)
    return d


def recon_dir(capture: str) -> Path:
    """``outputs/<row>/recon/``: the reconstruction of the row's capture (written by ``reconstruction``)."""
    d = row_dir(row_of(capture)) / "recon"
    d.mkdir(parents=True, exist_ok=True)
    return d


def agent_dir(row: str, name: str) -> Path:
    """``outputs/<row>/agents/<name>/``: an agent's transcripts, the images it saw and its verifier's verdicts
    (foreground, background, background_<name>, tune)."""
    d = row_dir(row) / "agents" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def scene_name(trees: str, background: str, articulated: bool = False, refine_tag: str = "") -> str:
    """A scene is its trees and its background: ``<trees>_<background>`` (``t0_default``, ``t2_spring``, ``initial_plain``).
    An articulated scene that has no name of its own gets ``_articulated`` (the physics stage names its copy
    ``<scene>_physics``). Trees of a refinement ablation carry its tag after a hyphen, as in ``t0-img_default``. The name
    then parses one way only, because the hyphen ends the trees and the next underscore starts the background."""
    if trees.startswith("grown"):          # a grown list's own name already carries its refinement's tag
        refine_tag = ""
    tag = check_refine_tag(refine_tag).lstrip("_")
    return f"{trees}{'-' + tag if tag else ''}_{check_background_name(background)}" + ("_articulated" if articulated else "")


def check_background_name(name: str) -> str:
    """A background record's name must read back from a scene name: letters, digits and underscores, not ending in ``articulated``."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", name) or name == "articulated" or name.endswith("_articulated"):
        raise ValueError(f"a background name is letters, digits and underscores (not ending in articulated), not {name!r}")
    return name


def check_generative_name(name: str) -> str:
    """A generated background's name: a valid background name that is not the measured ``default`` nor ``plain``."""
    check_background_name(name)
    if name in (DEFAULT, PLAIN):
        raise ValueError(f"{name!r} is reserved (the measured background, the plain ground); name the generated background otherwise")
    return name


def check_refine_tag(tag: str) -> str:
    """A refinement's tag is empty or an underscore and letters or digits (``_img``), so it reads back from a scene name."""
    if not re.fullmatch(r"(_[A-Za-z0-9]+)?", tag or ""):
        raise ValueError(f"a refinement tag is an underscore followed by letters and digits, not {tag!r}")
    return tag or ""


def scene_dir(row: str, scene: str) -> Path:
    """``outputs/<row>/scenes/<scene>/``: the layout, cameras and USD, and its renders."""
    d = row_dir(row) / "scenes" / scene
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_reconstruction() -> None:
    """Point ``reconstruction`` at this project's input frames and output root."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from reconstruction import config as reconstruction_config
    reconstruction_config.OUTPUTS_ROOT = OUTPUTS_ROOT
    reconstruction_config.row_dir = recon_dir          # outputs/<row>/recon/
    reconstruction_config.frames_of = capture_frames
