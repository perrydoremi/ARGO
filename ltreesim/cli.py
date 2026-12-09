"""Command-line interface. ``python -m ltreesim.cli FILE`` generates the trees a request file describes, layered over the package's ``trees.jsonc``. ``--list [COHORT]`` inspects the cache. The request file format is in ``ltreesim.request``. The CLI and the MCP server are thin layers over ``ltreesim.cohorts``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import cohorts, request


def _warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def _fail(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 1


def generate(file: str) -> int:
    if not Path(file).is_file():
        return _fail(f"{file} not found")
    req = cohorts.resolve(request.load(file), warn=_warn)
    kind = "static"
    if req.articulated is not None:
        kind = (f"articulated (link budget {req.articulated.max_links}, apples "
                f"{'detachable' if req.fruits.physics.detachable else 'fixed'}) + static")
    print(f"generating {req.count} {kind} tree(s): height {req.tree['mature_height_m']} m, "
          f"leaves={req.leaves.show}, fruits={req.fruits.grow}, child levels={req.tree['child_levels']}")

    result = cohorts.ensure_variants(req)
    print(f"\ncohort {result['cohort_id']} -> {result['cohort_dir']}")
    for v in result["variants"]:
        line = f"  {v['name']}: tree.json, tree.usd"
        if v.get("tree_articulated_usd"):
            art = v.get("meta", {}).get("articulated", {})
            line += f", tree_articulated.usd ({art.get('links', '?')} links)"
        meta = v.get("meta", {})
        if meta.get("extents"):
            line += f"  ({meta['extents']['height']:.2f} m tall"
            if meta.get("num_branches") is not None:
                line += f", {meta['num_branches']} branches"
            line += ")"
        print(line)
    return 0


def _kind(num_articulated: int, num_variants: int) -> str:
    """static, articulated, or how many of the variants carry the physics asset."""
    if num_articulated == 0:
        return "static"
    if num_articulated == num_variants:
        return "articulated"
    return f"{num_articulated}/{num_variants} articulated"


def show_cache(cohort_id: str) -> int:
    if cohort_id:
        try:
            info = cohorts.list_variants(cohort_id)
        except FileNotFoundError as exc:
            return _fail(str(exc))
        print(f"cohort {info['cohort_id']} -> {info['cohort_dir']}")
        variants = info["variants"]
        kind = _kind(sum(bool(v.get("tree_articulated_usd")) for v in variants), len(variants))
        print(f"  {kind}, leaves={_grows(info, 'leaves')}, fruits={_grows(info, 'fruits')}")
        for v in variants:
            art = ", articulated" if v.get("tree_articulated_usd") else ""
            print(f"  {v['name']}: {v['dir']}{art}")
        return 0

    rows = cohorts.list_cohorts()
    if not rows:
        print("no cohorts yet; run: python -m ltreesim.cli ltreesim/trees.jsonc")
        return 0
    print(f"{'cohort':<10} {'variants':>8}  {'kind':<12} leaves  fruits")
    for c in rows:
        print(f"{c['cohort_id']:<10} {c['num_variants']:>8}  "
              f"{_kind(c['num_articulated'], c['num_variants']):<12} "
              f"{str(_grows(c, 'leaves')):<6}  {_grows(c, 'fruits')}")
    return 0


def _grows(record: dict, organ: str):
    """Whether the cohort's apples grow, read from its recorded generation ('?' when the record does not say).
    Leaves are a render setting and are shown as the bud density."""
    gen = (record.get("generation") or {}).get(organ) or {}
    if organ == "leaves":
        buds = (gen.get("placement") or {}).get("buds_per_cm")
        return f"buds {buds}" if buds else "?"
    return gen.get("grow", "?")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ltreesim",
        description="Generate procedural apple trees. A request file only needs the fields that "
                    "differ from trees.jsonc, the base that lists every option with its description.",
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("file", nargs="?",
                      help="request file, layered over trees.jsonc (pass trees.jsonc itself for the defaults)")
    what.add_argument("--list", nargs="?", const="", metavar="COHORT",
                      help="show the cached cohorts, or one cohort's variants")
    args = parser.parse_args(argv)
    try:
        if args.list is not None:
            return show_cache(args.list)
        return generate(args.file)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        return _fail(str(exc))


if __name__ == "__main__":
    sys.exit(main())
