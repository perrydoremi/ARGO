"""Completion of a traced skeleton by ``ltreesim.traced``. The trunk is extended towards the target height. The free
pieces are attached to the tree and those with no junction are left out. The radii follow the pipe model.
``treebuild`` calls it for every tree."""

from __future__ import annotations

import logging
from pathlib import Path


log = logging.getLogger(__name__)


def complete_tree(src_tree: Path, out: Path, target_top_m: float | None = None, trunk_radius_m: float | None = None) -> dict:
    """``out/{tree.json, tree.usd, meta.json}`` from the skeleton tree file ``src_tree``. ``trunk_radius_m``: the
    trunk's base radius the pipe model is anchored to (default: the first trunk radius of the file)."""
    from ltreesim.tools import tree_complete
    return tree_complete.complete(src_tree, out, target_top=target_top_m or None, trunk_radius=trunk_radius_m)
