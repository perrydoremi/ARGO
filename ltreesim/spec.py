"""The tree spec: a small preset input (season, age, height) for LLM clients.

``validate_spec`` fills defaults and clamps fields. ``spec_to_request`` expands the spec into the request (over ``trees.jsonc``) that ``cohorts.resolve`` turns into a generation.
"""

from __future__ import annotations

import copy

from .request import base

DEFAULT_SPEC = {
    "leaves": False,
    "fruits": False,
    "fruit_color": [0.85, 0.08, 0.08],
    "leaf_density_multiplier": 1.0,
    "fruit_density_multiplier": 1.0,
    "branch_count_range": [15, 30],
    "branch_length_scale": [1.5, 1.8],
    "branch_levels": 1,
    # The tree height in metres, not a scale multiplier.
    "mature_height_m": 3.1,
    "notes": "",
}

SPEC_RANGES = {
    "leaf_density_multiplier": (0.3, 2.0),
    "fruit_density_multiplier": (0.3, 2.0),
    "branch_count_range": (4, 55),  # must stay < candidate_branches (60)
    "branch_length_scale": (0.8, 2.2),
    "branch_levels": (1, 2),
    "mature_height_m": (1.2, 4.5),
}

SYSTEM_PROMPT = """You translate an orchard scene request into parameters \
for a procedural apple-tree generator. Respond with ONLY a JSON object with \
exactly these keys (all optional, defaults shown):

{
  "leaves": false,              // foliage on branches (false = bare/dormant)
  "fruits": false,              // apples hanging on branches
  "fruit_color": [0.85,0.08,0.08], // RGB 0-1; KEEP THIS RED DEFAULT
  "leaf_density_multiplier": 1.0,  // 0.3-2.0 sparse..lush foliage
  "fruit_density_multiplier": 1.0, // 0.3-2.0 few..heavily loaded apples
  "branch_count_range": [15,30],// 4-55 branches per tree [min,max]
  "branch_length_scale": [1.5,1.8], // 0.8-2.2 branch length multiplier [min,max]
  "branch_levels": 1,           // 1 = primary branches only, 2 = adds sub-branches
  "mature_height_m": 3.1,       // ACTUAL TREE HEIGHT IN METERS, 1.2-4.5
  "notes": "one-line rationale"
}

Reason about season and phenology:
- dormant / winter / bare -> leaves=false, fruits=false
- spring / summer foliage -> leaves=true
- harvest / fruiting / fruit or apple detection -> leaves=true, fruits=true

[CRITICAL] Apples are RED. Always leave fruit_color at the red default unless
the request explicitly asks for another colour (e.g. "green apples", "Granny
Smith", "unripe"). Never choose green merely because the season is spring or
the fruit would be immature -- these scenes are used to train fruit detectors,
which need ripe red apples.

Reason about tree age using REAL HEIGHTS IN METERS. This is the single most
visible property of the scene, so always set it deliberately:
- newly planted whip / sapling (1st-2nd leaf) -> mature_height_m 1.3-1.8,
  branch_count_range [5,12], branch_length_scale [0.9,1.2], branch_levels 1
- young tree (3rd-4th leaf, not yet cropping) -> mature_height_m 1.9-2.4,
  branch_count_range [8,16], branch_length_scale [1.0,1.4], branch_levels 1
- mature bearing tree (default) -> mature_height_m 3.0-3.4, defaults otherwise
- old / tall / vigorous standard tree -> mature_height_m 3.8-4.5,
  branch_count_range [28,45], branch_levels 2

[CRITICAL] If the request calls the trees young, small, newly planted, or
saplings, mature_height_m MUST be below 2.5. If it calls them old, tall, or
mature, it MUST be above 3.5. Do not leave the default in those cases.
If the request says nothing about a property, keep its default."""


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def validate_spec(raw: dict | None) -> dict:
    """Fill defaults and clamp every field to its documented range."""
    spec = copy.deepcopy(DEFAULT_SPEC)
    raw = raw if isinstance(raw, dict) else {}
    for key in ("leaves", "fruits"):
        if key in raw:
            spec[key] = bool(raw[key])
    color = raw.get("fruit_color")
    if isinstance(color, (list, tuple)) and len(color) == 3:
        try:
            spec["fruit_color"] = [_clamp(float(c), 0.0, 1.0) for c in color]
        except (TypeError, ValueError):
            pass
    for key in ("leaf_density_multiplier", "fruit_density_multiplier", "mature_height_m"):
        try:
            spec[key] = _clamp(float(raw[key]), *SPEC_RANGES[key])
        except (KeyError, TypeError, ValueError):
            pass
    try:
        spec["branch_levels"] = int(
            _clamp(int(raw["branch_levels"]), *SPEC_RANGES["branch_levels"])
        )
    except (KeyError, TypeError, ValueError):
        pass
    for key in ("branch_count_range", "branch_length_scale"):
        value = raw.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            lo_lim, hi_lim = SPEC_RANGES[key]
            try:
                lo, hi = sorted(_clamp(float(v), lo_lim, hi_lim) for v in value)
                if key == "branch_count_range":
                    lo, hi = int(lo), int(hi)
                spec[key] = [lo, hi]
            except (TypeError, ValueError):
                pass
    if isinstance(raw.get("notes"), str):
        spec["notes"] = raw["notes"][:300]
    return spec


def spec_to_request(spec: dict, count: int = 1, articulated=False,
                    leaves: dict | None = None, fruits: dict | None = None) -> dict:
    """The request a validated spec stands for, as the overrides ``cohorts.resolve`` layers over ``trees.jsonc``.

    Only what the spec speaks about is set: the tree fields, whether leaves are shown and apples grow, the default densities scaled by the multipliers, and the apple colour. ``leaves`` / ``fruits`` are optional appearance overrides. ``articulated`` is the request's articulated block (or true/false).
    """
    defaults = base()
    leaf_mult, fruit_mult = float(spec["leaf_density_multiplier"]), float(spec["fruit_density_multiplier"])
    return {
        "count": int(count),
        "tree": {
            "mature_height_m": float(spec["mature_height_m"]),
            "branches_per_tree": [int(v) for v in spec["branch_count_range"]],
            "branch_length_scale": [float(v) for v in spec["branch_length_scale"]],
            "child_levels": int(spec["branch_levels"]),
        },
        "leaves": {
            "show": bool(spec["leaves"]),
            "placement": {"buds_per_cm": [d * leaf_mult for d in defaults["leaves"]["placement"]["buds_per_cm"]]},
            "appearance": dict(leaves or {}),
        },
        "fruits": {
            "grow": bool(spec["fruits"]),
            "placement": {"per_cm": [d * fruit_mult for d in defaults["fruits"]["placement"]["per_cm"]]},
            "appearance": {"color": [float(c) for c in spec["fruit_color"]], **(fruits or {})},
        },
        "articulated": articulated,
    }
