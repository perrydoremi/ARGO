"""Paths and defaults of the reconstruction.

``scripts/install.sh`` puts the external tools under the project root. Three environment variables override these
places: ``ARGO_COLMAP`` (the COLMAP binary, ``.envs/colmap/bin/colmap``), ``ARGO_FOUNDATION_STEREO`` (the
FoundationStereo checkout, ``third_party/FoundationStereo``) and ``ARGO_FS_PYTHON`` (its interpreter,
``.envs/foundation_stereo/bin/python``, which runs ``fs_infer.py``).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
#: Default output root. ``setup()`` replaces it and ``row_dir`` with the project's (``outputs/<input>/recon/``).
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "recon"


def is_fresh(out: Path, *sources: Path) -> bool:
    """True when ``out`` exists and is no older than any of the ``sources`` that exist."""
    if not out.exists():
        return False
    t = out.stat().st_mtime
    return all(s.stat().st_mtime <= t for s in sources if s.exists())


def newest(paths) -> Path | None:
    """The most recently modified of ``paths`` (None for none)."""
    paths = list(paths)
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def frames_of(capture: str) -> Path:
    """The input frames of a capture, from the project's ``inputs.toml``."""
    return _project().capture_frames(capture)


def _project():
    import sys
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from argo import config as project
    return project


def setup() -> None:
    """Take the project's output root (``ARGO_OUTPUTS``) before any stage runs."""
    _project().setup_reconstruction()

_LOCAL_COLMAP = PROJECT_ROOT / ".envs" / "colmap" / "bin" / "colmap"
COLMAP_BIN = Path(os.environ.get("ARGO_COLMAP", str(_LOCAL_COLMAP) if _LOCAL_COLMAP.exists() else (shutil.which("colmap") or "colmap")))
FOUNDATION_STEREO_ROOT = Path(os.environ.get("ARGO_FOUNDATION_STEREO", str(PROJECT_ROOT / "third_party" / "FoundationStereo"))).expanduser()
FOUNDATION_STEREO_PYTHON = Path(os.environ.get("ARGO_FS_PYTHON", str(PROJECT_ROOT / ".envs" / "foundation_stereo" / "bin" / "python"))).expanduser()
FOUNDATION_STEREO_CKPT = FOUNDATION_STEREO_ROOT / "pretrained_models" / "23-51-11" / "model_best_bp2.pth"

#: SfM registers every n-th source frame, at the working size.
FRAME_STEP = 2
WORK_SIZE = (600, 960)  # (width, height) in pixels: half of the 1200 x 1920 captures
STEREO_SCALE = 2.0    #: the stereo runs at this multiple of the working size (the source frames' full resolution)

#: COLMAP model of the shared camera. One focal length and one radial term keep a walk along a row straight.
CAMERA_MODEL = "SIMPLE_RADIAL"

#: Trellis of the filmed block (tall spindle). For other posts set ``post_height_m`` in ``inputs.toml``.
POST_HEIGHT_M = 2.45    #: a post's height above the ground: the metric reference
WIRE_RADIUS_M = 0.002    #: a trellis wire's radius


def row_dir(row: str) -> Path:
    d = OUTPUTS_ROOT / row
    d.mkdir(parents=True, exist_ok=True)
    return d
