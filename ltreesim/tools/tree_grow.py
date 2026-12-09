#!/usr/bin/env python
"""Grow a dormant tree through seasons (``ltreesim/tools/grow_season.py``) with the project's flower asset.

    python ltreesim/tools/tree_grow.py outputs/o-sunny_row1/trees/refined/tree_20.json out_dir
        [--seasons 1] [--crop-load 60] [--interpolate 0.5] [--static] [--leaves] [--articulated] [--no-assets]
        [any other grow_season.py option]

Every option is passed through. ``--no-assets`` leaves the flowers procedural. Apples are procedural
(``--apple-asset`` to use a file).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
FLOWER_ASSET = PROJECT_ROOT / "asset" / "usd" / "flower" / "flower.usdc"


def run(tree, out_dir, options: list | None = None, use_assets: bool = True) -> dict:
    """``grow_season.run`` on ``tree`` into ``out_dir`` with ``options`` (its command line options) and, with ``use_assets``,
    the project's flower asset. Returns the growth summary."""
    from ltreesim.tools import grow_season
    argv = [str(Path(tree).resolve()), str(Path(out_dir).resolve()), *(options or [])]
    if use_assets and "--flower-asset" not in argv:
        if not FLOWER_ASSET.is_file():
            raise FileNotFoundError(f"{FLOWER_ASSET} is missing")
        argv += ["--flower-asset", str(FLOWER_ASSET)]
    return grow_season.run(argv)


def main():
    args = [a for a in sys.argv[1:]]
    if "-h" in args or "--help" in args:
        print(__doc__)
        return
    use_assets = "--no-assets" not in args
    args = [a for a in args if a != "--no-assets"]
    if len(args) < 2 or args[0].startswith("-"):
        raise SystemExit(__doc__)
    try:
        print(json.dumps(run(args[0], args[1], args[2:], use_assets)))
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
