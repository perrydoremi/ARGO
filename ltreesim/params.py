"""The ``tree`` block, the cohort hash, and the helpers the option dataclasses share.

``TREE_DEFAULTS`` is the ``tree`` block of ``trees.jsonc``, read from the file so that the file is the only place the generator's defaults are written. ``cohort_hash`` hashes what a cohort is generated from (``cohorts.Request.generation``) into the cohort id: the tree block, the leaves' placement, the scans and whether, where and how large the apples grow.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict

from .request import base

#: Height the generated trees come out at before scaling: the mean trunk top
#: of the 24 bundled scans (1.7 to 3.2 m each).
BASE_TREE_HEIGHT_M = 2.35

#: name -> default of the request's ``tree`` block. The generator scales every tree by ``mature_height_m / BASE_TREE_HEIGHT_M``.
TREE_DEFAULTS = base()["tree"]

#: Per-level growth defaults used to extend the per-level lists when
#: ``child_levels`` is raised without supplying them.
LEVEL_DEFAULTS = {
    "child_branch_prob": [0.7, 0.5],
    "child_radius_scale": [[0.5, 0.7], [0.5, 0.8]],
    "child_length_scale": [[0.3, 0.5], [0.5, 0.8]],
}


def validate_tree(raw: dict | None, warn=None) -> dict:
    """Merge ``raw`` over the tree defaults and return the complete tree block.

    Values are taken as-is. This layer catches the mistakes that would
    otherwise be silent: unknown keys, per-level lists whose length does not
    match ``child_levels`` (extended from ``LEVEL_DEFAULTS`` when too short)
    and child scales that would not shrink.
    """
    warn = warn or (lambda msg: None)
    raw = raw if isinstance(raw, dict) else {}
    tree = copy.deepcopy(TREE_DEFAULTS)
    for key, value in raw.items():
        if key not in TREE_DEFAULTS:
            warn(f"unknown tree field {key!r} is ignored")
        else:
            tree[key] = copy.deepcopy(value)

    levels = int(tree["child_levels"])
    if levels < 0:
        raise ValueError(f"child_levels must be >= 0, got {tree['child_levels']!r}")
    for key, defaults in LEVEL_DEFAULTS.items():
        values = tree[key]
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{key} must be a list with one entry per branch level, got {values!r}")
        values = list(values)
        if len(values) < levels:
            values += [defaults[min(i, len(defaults) - 1)] for i in range(len(values), levels)]
            warn(f"{key} extended to {values} to match child_levels={levels}")
        elif len(values) > levels:
            values = values[:levels]
            warn(f"{key} truncated to {values} to match child_levels={levels}")
        tree[key] = values
    for key in ("child_radius_scale", "child_length_scale"):
        for lo, hi in tree[key]:
            if not 0.0 < float(lo) <= float(hi) < 1.0:
                raise ValueError(f"{key} entries must be [min, max] within (0, 1), got {[lo, hi]}")
    return tree


def height_scale(tree: dict) -> float:
    return round(float(tree["mature_height_m"]) / BASE_TREE_HEIGHT_M, 6)


def cohort_hash(generation: dict) -> str:
    """Stable 8-hex cohort id of a generation dict."""
    return hashlib.sha1(json.dumps(generation, sort_keys=True, default=str).encode()).hexdigest()[:8]


# ------------------------------------------------------ request option classes


def _kind(value) -> str | None:
    """The JSON kind of a value, for the one-line type errors."""
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, (list, tuple)):
        return "a list"
    if isinstance(value, dict):
        return "an object"
    return None


def build(cls, values: dict | None):
    """Construct a dataclass from field overrides. An unknown key or a value of another kind than the default is an error. ``validate()`` runs when defined."""
    values = dict(values or {})
    fields = cls.__dataclass_fields__
    unknown = [k for k in values if k not in fields]
    if unknown:
        raise ValueError(f"unknown {cls.__name__} field(s): {unknown}")
    for key, value in values.items():
        want, got = _kind(fields[key].default), _kind(value)
        if want and got and want != got:
            raise ValueError(f"{key} must be {want}, got {value!r}")
    obj = cls(**values)
    if hasattr(obj, "validate"):
        obj.validate()
    return obj


def normalised(obj) -> dict:
    """JSON-normalised dict of a dataclass (tuples become lists) so stored copies compare equal."""
    return json.loads(json.dumps(asdict(obj)))


class Overrides:
    """Mixin for the request's option dataclasses: JSON in, JSON out."""

    def to_dict(self) -> dict:
        return normalised(self)

    @classmethod
    def from_dict(cls, values: dict | None = None):
        return build(cls, values)


def organ_block(cls, block: dict | None, warn=None):
    """The request's ``leaves`` / ``fruits`` block as its organ dataclass ``cls``. The block holds the boolean (``show`` for leaves, ``grow`` for apples) and the ``placement`` / ``appearance`` / ``physics`` sub-blocks. Each sub-block is built by the dataclass of the matching field.

    Unknown sub-blocks warn and are ignored. A wrong type or an unknown field inside a sub-block is an error.
    """
    warn = warn or (lambda msg: None)
    name = cls.__name__.lower()
    block = {} if block is None else block
    if not isinstance(block, dict):
        raise ValueError(f'"{name}" must be a JSON object')
    fields = cls.__dataclass_fields__
    kwargs = {}
    for key, value in block.items():
        if key not in fields:
            warn(f'unknown "{name}" field {key!r} is ignored (expected: {sorted(fields)})')
        elif key in ("grow", "show"):
            if not isinstance(value, bool):
                raise ValueError(f'"{name}": {key} must be true or false, got {value!r}')
            kwargs[key] = value
        elif not isinstance(value, dict):
            raise ValueError(f'"{name}": {key} must be a JSON object')
        else:
            try:
                kwargs[key] = build(fields[key].default_factory, value)
            except ValueError as exc:
                raise ValueError(f'"{name}.{key}": {exc}') from None
    return cls(**kwargs)
