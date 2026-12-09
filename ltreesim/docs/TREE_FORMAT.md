# The tree file (`ltree/2`)

`tree.json` is L-TreeSim's only representation of a tree, the parametric axial tree of the paper: what the generator and the traced path write, what the
meshes, the physics asset and the leaves are built from, what growth and pruning edit, and what is saved. There is
no other internal tree structure: the loaded file is the state (`ltreesim/tree.py`). This page is the reference.

## File

```json
{"format": "ltree/2", "t": 3.0, "key": true, "season": 1, "stage_name": "harvest", "day": 180.0, "ledger": {...}, "organs": [
 {"id": 0, "type": "trunk",  "parent": null, "at": null, "pts": [[0,0,0],[0.01,0,1.4],[0.02,0.02,2.9]], "r": [0.05,0.03,0.008], "born_at": 0.0, "removed_at": null},
 {"id": 1, "type": "branch", "parent": 0, "at": 0.45, "pts": [[0.012,0.009,1.26],[0.2,0.1,1.35],[0.6,0.25,1.42]], "r": [0.012,0.009,0.004], "born_at": 0.0, "removed_at": null},
 {"id": 2, "type": "bud",    "parent": 1, "at": 1.0,  "pts": [[0.6,0.25,1.42],[0.604,0.253,1.423]], "r": [0.002,0.002], "born_at": 0.0, "removed_at": null},
 {"id": 3, "type": "flower", "parent": 2, "at": 1.0,  "pts": [[0.604,0.253,1.423],[0.604,0.253,1.393]], "r": [0.0015,0.003], "born_at": 1.0, "removed_at": null},
 {"id": 4, "type": "fruit",  "parent": 3, "at": 1.0,  "pts": [[0.604,0.253,1.393],[0.604,0.253,1.358]], "r": [0.0015,0.035], "born_at": 2.15, "removed_at": null}
]}
```

Metres, the tree's own frame: origin at the trunk foot on the ground, z up, x along the row. `save` writes one organ
per line in id order, and `load(save(tree))` reproduces the file byte for byte.

| header | content |
|---|---|
| `format` | `"ltree/2"` |
| `t` | phenological time, a real number that keeps increasing across seasons: four key stages per season at the integers (`stage = t mod 4`: 0 dormant, 1 bud_break, 2 bloom, 3 harvest, and `season = floor(t / 4) + 1`). `null` for an unfinished pipeline output (a reconstruction before bridging or refinement) |
| `key` | `true` for a key tree (the generator's output at an integer t), `false` for a tree derived between two key trees |
| `season`, `stage_name` | derived from `t` and written for readers |
| `derived_from` | on a derived tree: `[k, k + 1]`, the two key trees it was interpolated from |
| `day` | the calendar day the growth curve maps `t` to (metadata, `ltreesim.calendar`) |
| `ledger` | the season's record the growth rule writes (`ltreesim.growth`): the tree's age, the bud fates drawn at bud break, the crop counts |
| `physics` | optional, absent by default: overrides for one tree, `{"material": {…}, "solver": {…}, "segmentation": {…}}` with fields of `tree_physics.MaterialParams` / `SolverParams` / `links.SegmentationConfig` |

| organ field | content |
|---|---|
| `id` | integer, unique, never reused. The trunk is 0. Ids are assigned in creation order, so children sort after parents |
| `type` | `trunk`, `branch`, `bud`, `flower`, `fruit` |
| `parent` | the organ it hangs on, `null` for the trunk (and for a not-yet-attached fragment of an intermediate tree) |
| `at` | arc-length fraction along the parent's polyline where the organ hangs, in [0, 1]. `at = 1` on a bud is axis continuation |
| `pts` | the organ's polyline, ≥ 2 points. `pts[0]` is the base and lies on the parent at `at` (within 2 mm) |
| `r` | the radius at every point of `pts`, same length |
| `born_at` | the real-valued time the organ appeared (`null` only in an unfinished tree). An organ is on the tree from its `born_at` on |
| `removed_at` | the real-valued time it was pruned, thinned, dropped or picked, at its exact t inside the interval, `null` while present. Removed organs keep their record, so a derived tree can show them going |
| `phys` | optional, absent by default: `density_kg_m3`, `youngs_modulus_pa`, `bend_limit_deg`, and on a fruit also `break_force_n`, `break_hold_s`, `snap_force_ratio`, `stiffness_nm_per_rad`, `damping_nm_s_per_rad` |

Allowed relations: trunk → branch or bud, branch → branch or bud, bud → branch (a shoot) or flower, flower → fruit. Leaves are
not organs: they are drawn from the buds at render time (`ltreesim/leaves.py`).

Geometry by type, all with the same two fields:

| type | `pts` | `r` |
|---|---|---|
| trunk, branch | the woody axis, base to tip | radius at each point, non-increasing |
| bud | [base on the parent, tip], a 5 mm stub whose direction is the leaf spiral angle (or straight down for a fruit bud) | the bud's radius, twice |
| flower | after petal fall: [pedicel base on the bud, receptacle centre] | [pedicel radius, receptacle radius] |
| fruit | [receptacle centre, fruit centre] | [stem radius, fruit radius] |

## Invariants (`Tree.validate`)

1. Exactly one trunk, organ 0, with no parent.
2. Every other organ reaches the trunk through its parents, with no cycles. An unfinished tree may hold unattached
   organs, but a formal one, key or derived, may not.
3. Every parent → child pair is in the allowed relations.
4. `pts[0]` lies on the parent at `at`.
5. Between key trees (`check_ids(before, after)`): every id keeps its type, parent, base point and `born_at` (`at`
   is rescaled when the parent elongates), removed organs stay recorded, new organs are born inside the interval,
   nothing new hangs on a removed organ.

`Tree.load(path, strict=False)` drops a malformed record and, transitively, what hung on it (`tree.dropped` lists
them) and keeps the rest. `strict=True` (the default) raises instead.

## Operations

| operation | what it does |
|---|---|
| `parent(id)`, `children(id)`, `ancestors(id)`, `subtree(id)`, `level(id)` | the queries. `ancestors` is the path to the trunk |
| `add(type, parent, at, pts, r, born_at, …)` | a new organ (relation checked, base on the parent, `snap=True` moves it there) |
| `attach(id, parent, at, prefix_pts, prefix_r)` | an unattached organ gets its parent and the bridge is prepended |
| `grow(id, pts, r)` | elongate or thicken only: base fixed, never shorter, never thinner |
| `set_geometry(id, pts, r)` | a free edit of an intermediate tree (refinement). Children follow |
| `prune(id, t)` | the paper's *remove*: `removed_at = t` on the organ and everything on it at that time. t may be fractional, and the next key tree is derived from the pruned state |
| `events(before, after)` | the `grow` / `add` / `prune` list between two files, each with its exact time |
| `bridged(before, after)` | the organs attached between two files, with their bridge lengths |

Growth and pruning never delete a record, so ids are stable, and a tree at `t+1` carries every organ of the tree at
`t`. The growth rule (`ltreesim.growth`, [GROWTH.md](GROWTH.md)) advances key to key, `ltreesim.interpolate` gives the tree
at any t between two key trees from those two files alone, and `ltreesim.calendar` maps t to calendar days.
