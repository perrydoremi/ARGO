"""Command line: ``python -m reconstruction.cli <stage> --row <capture> [...]``.

Stages: ``sfm`` (COLMAP poses, row frame), ``stereo`` (pseudo-stereo pairs at full resolution, FoundationStereo),
``fuse`` (voxel-fused row cloud, ground plane) and ``register`` (the skipped frames localised), or ``all``.
``register`` is not part of ``all``. The foreground agent (``reasoning.foreground.agent``) decides the row layout.
"""

from __future__ import annotations

import argparse
import logging

from . import config, fuse, register, sfm, stereo

STAGES = ("sfm", "stereo", "fuse", "register")


def run_stage(stage: str, row: str, force: bool) -> None:
    if stage == "sfm":
        sfm.run(row, force=force)
    elif stage == "stereo":
        stereo.run(row, force=force)
    elif stage == "fuse":
        info = fuse.fuse(row)
        logging.getLogger("reconstruction").info("%s: %d voxels", row, info["voxels"])
    elif stage == "register":
        register.run(row, force=force)
    else:
        raise ValueError(stage)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ("all",))
    ap.add_argument("--row", nargs="+", default=["o-sunny_row1"], help="capture names: the output names of inputs.toml")
    ap.add_argument("--force", action="store_true", help="recompute cached sfm / stereo / register outputs")
    args = ap.parse_args(argv)
    config.setup()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    stages = ("sfm", "stereo", "fuse") if args.stage == "all" else (args.stage,)
    for row in args.row:
        for stage in stages:
            run_stage(stage, row, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
