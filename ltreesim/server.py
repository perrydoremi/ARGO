"""L-TreeSim MCP server (stdio).

Generates apple trees (blended from scanned ones) as static USD meshes, optionally with an articulated physics tree per variant.

Run from the repository root with ``python -m ltreesim.server``. Clients spawn it via ``StdioServerParameters`` the same way.

Tools are plain ``def`` so FastMCP runs them in a worker thread and a long generation does not block the stdio event loop. Results are JSON strings with absolute paths.
"""

from __future__ import annotations

import json
import sys

from mcp.server.fastmcp import FastMCP

from ltreesim import cohorts
from ltreesim import spec as spec_mod
from ltreesim.generator import scans
from ltreesim.params import BASE_TREE_HEIGHT_M

mcp = FastMCP("l-treesim")


def _dumps(obj) -> str:
    return json.dumps(obj, indent=2, default=str)


@mcp.tool()
def generate_trees(spec: dict | None = None, count: int = 1,
                   articulated: bool = False,
                   articulated_options: dict | None = None,
                   leaves: dict | None = None, fruits: dict | None = None) -> str:
    """Generate (or fetch cached) apple-tree variants for a tree spec.

    Idempotent top-up: variants are cached per spec under
    outputs/ltreesim/<cohort_id>/lt_<seed>/, cached variants are reused, and only
    missing seeds are generated (about half a second per tree, CPU). Generation runs the
    generator in process. Each variant gets tree.usd
    (Z-up, meters, defaultPrim /tree with wood/leaves/fruits meshes),
    meta.json and tree.json (the tree: every trunk, branch, bud, flower and
    fruit organ with its parent, attachment, polyline and radii).

    With articulated=true every returned variant ALSO carries
    tree_articulated.usd: a self-contained physics asset (capsule rigid-body
    links chained by elastic D6 joints whose stiffness integrates the tapered
    beam compliance and whose rest angles cancel gravity, PhysX articulation,
    green-apple-wood constants, at most max_links links) built from
    tree.json. The real tree.usd geometry rides on the links (capsule
    colliders are render guides). The root prim carries class:tree semantics
    and the leaves are visuals. The tree's apples hang on it as the base
    request's fruits.physics says. With detachable true (the default) they are
    rigid bodies on stems that give when the stem force stays above
    stem_break_force_n for stem_break_hold_s. With detachable false they are
    drawn fixed on their link. Articulated files are backfilled into cached
    cohorts without regeneration and rebuilt when the options change. They
    never fork the cache.

    articulated_options: optional object {enabled, max_links, mesh_visuals,
    show_colliders, material, segmentation, solver}, the request file's
    "articulated" block. It replaces the articulated argument, so it must
    carry "enabled": true to build the physics asset.
    leaves / fruits: optional appearance overrides (the request file's
    leaves.appearance / fruits.appearance fields, e.g. leaves={"aspect": 0.6},
    fruits={"color": [0.2, 0.6, 0.1]}). Whether they grow and where
    comes from the spec (leaves, fruits, density multipliers). The leaf
    appearance and the apple colour apply in place to cached cohorts without
    regenerating. The apple sizes are part of the cohort id and generate new
    trees.

    spec: spec object. Omitted/unknown fields fall back to defaults and
    out-of-range values are clamped (see the spec_guide tool for fields,
    ranges, and an LLM authoring prompt). count: number of distinct variants.

    Returns JSON: {cohort_id, cohort_dir, spec, generation, leaves, fruits,
    assets, articulated, variants: [{name, dir, tree_usd, tree_articulated_usd?,
    tree_json, meta: {extents, z_range, face_counts, num_branches,
    branches_per_level, num_buds?, leaves?, fruits?, articulated?}}]} with all
    paths absolute. `generation` is what the trees were generated from (the
    tree block and, per organ, whether it grows and where). The cohort id
    hashes it.
    """
    validated = spec_mod.validate_spec(spec)
    req = cohorts.resolve(spec_mod.spec_to_request(
        validated, count, articulated_options or bool(articulated), leaves, fruits))
    result = cohorts.ensure_variants(req)
    result["spec"] = validated
    return _dumps(result)


@mcp.tool()
def validate_spec(spec: dict) -> str:
    """Validate a tree spec: fill defaults, clamp ranges, compute its cohort.

    Returns JSON {"spec": <validated spec>, "generation": <what the trees are
    generated from>, "cohort_id": "<8-hex>"}. The cohort is the one
    generate_trees would use for this spec.
    """
    validated = spec_mod.validate_spec(spec)
    req = cohorts.resolve(spec_mod.spec_to_request(validated))
    return _dumps({"spec": validated, "generation": req.generation, "cohort_id": req.cohort_id})


@mcp.tool()
def spec_guide() -> str:
    """The tree spec authoring guide for LLM clients.

    Returns JSON {"default_spec", "ranges", "system_prompt",
    "base_tree_height_m"}. system_prompt is a ready-to-use system prompt that
    maps a natural-language scene request onto a spec JSON object.
    """
    return _dumps({
        "default_spec": spec_mod.DEFAULT_SPEC,
        "ranges": {k: list(v) for k, v in spec_mod.SPEC_RANGES.items()},
        "system_prompt": spec_mod.SYSTEM_PROMPT,
        "base_tree_height_m": BASE_TREE_HEIGHT_M,
    })


@mcp.tool()
def list_cohorts() -> str:
    """List every cached cohort: JSON [{cohort_id, cohort_dir, generation, num_variants, num_articulated}]."""
    return _dumps(cohorts.list_cohorts())


@mcp.tool()
def list_variants(cohort_id: str) -> str:
    """List a cohort's cached variants without generating anything.

    Returns the same per-variant records as generate_trees, so a client can
    rebuild a scene from an existing cohort. Raises if the cohort does not
    exist.
    """
    return _dumps(cohorts.list_variants(cohort_id))


@mcp.tool()
def info() -> str:
    """Service info: JSON {outputs_root, scans, usd_core_version}."""
    try:
        import pxr
        usd_version = getattr(pxr, "__version__", "unknown")
    except ImportError:
        usd_version = "unavailable"
    return _dumps({
        "outputs_root": str(cohorts.outputs_root()),
        "scans": len(scans()),
        "usd_core_version": usd_version,
    })


if __name__ == "__main__":
    print("[l-treesim] serving on stdio", file=sys.stderr)
    mcp.run()
