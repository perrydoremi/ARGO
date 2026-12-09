# How trees are generated

L-TreeSim generates every tree itself, in process, from 24 apple trees scanned at Cornell (`ltreesim/data/scans`, one JSON per tree, where `sources.txt` names the block, row and tree of each). A scan is in centimetres with the trunk root at the origin: `trunk_points`, `trunk_radius`, and per branch `branch_points` (its centerline), `branch_points_radius` (the radius at each point) and `branch_internode_ratio` (where it attaches, as a fraction of the trunk's arc length). The scan set is part of every cohort id, so replacing the scans starts a fresh cache.

`ltreesim/generator.py` turns one seed and the request's `tree` block into a tree (`tree.json`, [TREE_FORMAT.md](TREE_FORMAT.md)) and its wood mesh, in about half a second. The scanned trees are 1.7 to 3.2 m tall and `mature_height_m` scales against their mean, so a requested height is met on average.

## The steps

1. **Trunk.** `trunks_blended` scans are picked at random and their trunk centerlines averaged with random weights. Each picked scan contributes its branch attachment heights, resampled to a random count in `branches_per_tree`, and the lists are averaged into the new trunk's attachment heights. The base radius comes from one of the picked scans and tapers linearly to a tip radius drawn from `trunk_tip_radius_m`.
2. **Branch pool.** `candidate_branches` new branches are blended from the scanned ones. Each candidate picks a random height, takes the `blend_pool_size` scanned branches closest to that height, averages `blend_count` of them (weighted by closeness) and borrows the direction of one of them. A radius offset from `radius_offset_range_m` and a length scale from `branch_length_scale` are drawn once per tree, and both fade with height. Radii taper linearly to a tip radius from `branch_tip_radius_m`.
3. **Attachment.** At every attachment height, one of the five closest candidates within 20 cm in height is planted on the trunk centerline: shrunk until thinner than the trunk there, capped in length (60 % of the trunk height at the bottom falling to 5 % at the top), turned to a random azimuth.
4. **Overlaps.** Primary branches that run into another one are turned about the trunk axis up to `collision_retries` times, then dropped.
5. **Children.** For each of `child_levels` levels: every parent grows a child with probability `child_branch_prob`. The child is a copy of a sibling that points at least somewhat elsewhere (`attach_pool_size` least aligned siblings to pick from), scaled by `child_length_scale` and `child_radius_scale`, planted at a random point of the parent within `child_start_index_range` of its 100 centerline points, thinner than the parent there, clear of the trunk, and turned or dropped if it runs into a primary branch.
6. **Scale.** Everything is scaled by `mature_height_m` over the scans' mean height (`BASE_TREE_HEIGHT_M`, 2.35 m), points and radii alike.
7. **Buds.** Bud organs are spaced evenly along every branch between the `start_fraction` and `end_fraction` of `leaves.placement`, `buds_per_cm` of them per level (0 = none), each pointing out of its branch at the next angle of the leaf spiral. The leaves are drawn from them later by `ltreesim/leaves.py` when `leaves.show` is on, `per_bud` at each bud, seeded by the bud's id, and can be restyled (`leaves.appearance`) or hidden without regenerating.
8. **Apples.** With `fruits.grow`, `ltreesim/fruits.py` places every apple as three organs, a bud on the branch, a flower after petal fall (the pedicel) and the fruit, hanging straight down. An apple that would overlap a branch or another apple is moved, then dropped.
9. **Wood mesh.** Each woody organ becomes a closed tube swept along its polyline with the tree's radii: rings every 6 to 10 cm, 6 to 16 vertices per ring by radius, written as `/tree/wood` in `tree.usd`. The apples are written as `/tree/fruits`.

The seed drives one random stream, so a seed and a `tree` block always give the same tree.

## What a variant contains

| file | content |
|---|---|
| `tree.json` | the tree: trunk, branches, buds, flowers and fruits as organs ([TREE_FORMAT.md](TREE_FORMAT.md)) |
| `tree.usd` | the wood and apple meshes (Z-up, metres, default prim `/tree`). The `leaves` mesh is added in place when leaves are shown |
| `meta.json` | seed, what the tree was generated from, extents, face and branch counts, and the stamps that tell a rerun what is already up to date |

## What makes a cohort

`trees.jsonc` describes every setting in one line. The cohort id hashes the `tree` block, `leaves.placement` (the buds) and `fruits` (`grow`, `placement` and the apple sizes), so changing any of those generates new trees. `leaves.show`, the leaves' `appearance`, the apple colour, `fruits.physics` and the `articulated` block are applied to the cached trees in place.

## Trees on a traced skeleton

`ltreesim.traced` finishes an *intermediate* tree file that a reconstruction wrote (`t: null`, with the trunk and the
chains it could attach as organs with their parent and `at`, the fragments it could not as organs with
`parent: null`). Nothing is resampled: every measured polyline stays point for point. Four operations, each an edit
of the tree:

1. `extend_leader(tree, target_top_m)`: the trunk is grown along the direction in which it ends towards the target
   height, by at most 0.30 m. A trunk that would need more stays below it (`leader_short_m` in the report).
2. `attach_fragments(tree)`: every unattached organ, longest first, is attached where a junction costs least (gap,
   insertion angle and radius ratio, and gaps over 0.35 m are never bridged) by a cubic Hermite bridge prepended to the
   organ. The pass repeats while it attaches anything.
3. `drop_unattached(tree)`: what found no junction is removed with everything that hangs on it, so the completed
   tree is one connected tree.
4. `allometric_radii(tree)`: the pipe model (exponent 2.49, as in the growth) anchored to the trunk's measured base
   radius, never below 1.5 mm. The branch radii of the input are not used.

```python
from ltreesim.traced import complete_traced
from ltreesim.tree import Tree
tree = Tree.load("tree.json")
report = complete_traced(tree, target_top_m=3.1)   # leader_added_m, attached (one record per bridge), dropped (one per removed piece), unattached
tree.save("tree.json")
```

Which organs were bridged is not stored in the tree: it is the diff between the file before and after
(`ltreesim.tree.bridged(before, after)`), which stable ids make exact. The callers mesh the result with
`generator.write_tree_usd` as for any tree.
