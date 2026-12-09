"""The tree file: ``ltreesim.tree`` re-exported, plus the woody organs as parallel lists (``woody_lists``)."""

from __future__ import annotations

import sys

import numpy as np

from argo import config

if str(config.PROJECT_ROOT) not in sys.path:      # ltreesim sits at the project root
    sys.path.insert(0, str(config.PROJECT_ROOT))

from ltreesim.tree import TREE_FILENAME, WOODY, Tree, arc_length, bridged, fraction_at  # noqa: E402,F401


def woody_lists(tree: Tree) -> dict:
    """The present woody organs hanging on the trunk, pre-order, as parallel lists (ids, points, radii, level, parent index, attach index)."""
    ids = [k for k in tree.subtree(0) if tree[k]["type"] in WOODY]
    index = {k: i for i, k in enumerate(ids)}
    out = {"ids": ids, "points": [], "radii": [], "level": [], "parent": [], "attach_index": []}
    for k in ids:
        o = tree[k]
        pts = tree.pts(k)
        out["points"].append(pts)
        out["radii"].append(tree.r(k))
        out["level"].append(tree.level(k))
        p = o["parent"]
        if p is None:
            out["parent"].append(None)
            out["attach_index"].append(None)
        else:
            out["parent"].append(index[p])
            s = arc_length(tree.pts(p))
            out["attach_index"].append(int(np.argmin(np.abs(s - float(o["at"]) * s[-1]))))
    return out


__all__ = ["TREE_FILENAME", "Tree", "bridged", "fraction_at", "woody_lists"]
