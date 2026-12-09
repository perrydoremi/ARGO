# L-TreeSim

L-TreeSim generates procedural apple trees as USD assets: blended from 24 scanned Cornell apple trees (bundled), seeded and reproducible, about half a second per tree, with its own leaves, apples and an optional **articulated physics tree** for robotics simulation in Isaac Sim / PhysX. Use it from this repo with `python -m ltreesim.cli`, or as an MCP service over stdio. It needs only numpy and usd-core. In ARGO it is the tree model of the paper: a reconstructed tree is one tree file ([docs/TREE_FORMAT.md](docs/TREE_FORMAT.md)), which the same code meshes, simulates and grows.

## Setup

L-TreeSim lives inside the ARGO repository and runs in its driver environment (numpy, usd-core, mcp: `requirements-driver.txt`
at the repository root). Every command below runs from the repository root.

```bash
source .venv/bin/activate
```

## Generate trees

```bash
python -m ltreesim.cli ltreesim/trees.jsonc                              # the base: 3 static trees, no leaves, no apples
python -m ltreesim.cli ltreesim/examples/articulated_leaves_fruits.jsonc # 2 physics trees with leaves and apples
python -m ltreesim.cli --list                                            # what is cached (outputs/ltreesim/)
```

A request file is JSON with `//` comments. `trees.jsonc` is the base: every field of every block at its default, with a one-line description. Any other request file is layered over it, so it only needs the fields that differ. `examples/` has a file for each of the other three kinds of tree below, plus a deeper-branching shape.

| block | decides | changing it |
|---|---|---|
| `tree` | the trunk and branches: height, branch counts and lengths, child levels, how the scans are blended | generates new trees (hashed into the cohort id) |
| `leaves` | the buds of the tree (`placement`: where along the branches, how dense) and the leaves drawn from them: `show` (a render setting) and `appearance` (blade shape, colour). Leaves are visuals: they are not in the tree file and have no physics | `placement` generates new trees (hashed). `show` and `appearance` are applied in place, under a second |
| `fruits` | the apples, organs of the tree: `grow`, `placement` (where, how dense), `appearance` (size, stem, colour), `physics` (how an apple hangs: `detachable`, the stem's break force, density) | `grow`, `placement` and the sizes generate new trees (hashed). The colour is applied in place. `physics` rebuilds the physics tree in place |
| `assets` | USD files drawn at the organs instead of the procedural shapes: `apple`, `flower` (Z up, metres), `flower_width_m`, `flower_bud_scale`, and `bark`, a seamless image wrapped around every trunk and branch (`bark_tile_m` around) | applied in place (the wood and apples' look and the physics tree) |
| `articulated` | the physics tree itself: `enabled`, `max_links`, the joint model and wood constants, the link rules and the PhysX solver | rebuilt in place |

The four kinds of tree:

| you want | put in your request file |
|---|---|
| static, bare | nothing: `python -m ltreesim.cli ltreesim/trees.jsonc` builds the base as it is |
| static with leaves and apples | `"leaves": {"show": true}, "fruits": {"grow": true}` |
| physics, bare | `"articulated": {"enabled": true}` |
| physics with leaves and apples | both of the above |

Unknown fields at the top level or directly in a block are ignored with a warning. An unknown field inside a nested object (`placement`, `appearance`, `physics`, `material`, `segmentation`, `solver`) or in `assets`, and a wrong type, are one-line errors.

Each run writes `outputs/ltreesim/<cohort_id>/lt_<seed>/`:

- `tree.json` — the tree ([docs/TREE_FORMAT.md](docs/TREE_FORMAT.md)): every trunk, branch, bud, flower and fruit organ with its parent, attachment point, polyline, radii and times. L-TreeSim's only representation: what it loads, simulates, grows ([docs/GROWTH.md](docs/GROWTH.md)) and saves
- `tree.usd` — static mesh (Z-up, metres, defaultPrim `/tree`, meshes `wood`, `fruits` and, when shown, `leaves`). A grown tree also has `flowers`. With the request's `assets` block the apples and flowers are instanceable references to the given USD files instead, see [docs/GROWTH.md](docs/GROWTH.md)
- `tree_articulated.usd` — the physics tree: capsule links, elastic joints sized from beam theory with gravity pre-compensation of the wood (apples bend the branches), the mesh riding on the links, apples on breakable stems, leaves as visuals (only with `articulated`)
- `meta.json` — seed, what the tree was generated from, extents, face and branch counts, and the stamps that tell a rerun what is already up to date

Runs are cached and reproducible: seed k always gives the same `lt_k`, rerunning a file generates only missing seeds, and an unchanged request touches nothing.

## Use the trees

Reference `tree_articulated.usd` under a translated `Xform` in any scene. The fixed root joint holds it at the placed pose while the branches simulate. `tree.usd` is the plain mesh for static scenes.

To watch trees move, compose a row of them and blow wind through it (the second step needs Isaac Sim and records an mp4 plus metrics):

```bash
python ltreesim/tools/build_articulated_scene.py --variants outputs/ltreesim/<cohort_id> \
    --rows 1 --per-row 2 --in-row-spacing 0.5 --row-spacing 3.0 --out results/row/scene.usd

scripts/run_isaac.sh ltreesim/tools/simulate_wind.py --scene results/row/scene.usd \
    --wind-speed 14 --wind-dirs 90 0 270 --segment-seconds 4 --gust 0.5 \
    --headless --record results/row/wind --metrics-json results/row/wind/metrics.json
```

`scripts/run_isaac.sh` runs the Isaac script under Isaac Sim's python (`ISAAC_SIM_PATH` selects the install) and resolves relative paths against the repo. The scene's ground carries a metre grid in a sage green and the recordings a soft light sky (`--ground-color` on the scene builder, `--sky-top` and `--sky-horizon` on the wind driver change them, sRGB 0-1). `--still FILE` renders one frame of the settled scene instead of a run, and `--hold` keeps the window open after one.

## MCP server

Spawn the server as a module from the repository root: `StdioServerParameters(command="<driver python>", args=["-m", "ltreesim.server"], cwd="<repo>")`. Results are JSON with absolute paths.

| tool | purpose |
|---|---|
| `generate_trees(spec, count, articulated?, articulated_options?, leaves?, fruits?)` | generate or fetch cached variants |
| `validate_spec(spec)` | fill defaults, clamp ranges, return what the trees would be generated from and the cohort id |
| `spec_guide()` | defaults, ranges and an LLM system prompt for authoring specs |
| `list_cohorts()`, `list_variants(cohort_id)` | inspect the cache |
| `info()` | outputs root, number of scans, usd-core version |

## Layout

```
ltreesim/                 the package (all paths below are under it)
  cli.py, server.py         the two entry points: the command (python -m ltreesim.cli) and the MCP service (python -m ltreesim.server)
  trees.jsonc               the base request, every setting described
  growth.jsonc              the growth settings
  examples/                 partial requests layered over the base
  generator.py              new trees from the scans, and their wood mesh
  data/scans/               the 24 scanned apple trees (sources.txt names each)
  tree.py                   the tree format (tree.json): load, save, queries, growth, pruning, validation
  growth.py, interpolate.py, calendar.py
                            a season key stage by key stage (the bud-fate rule), trees between key stages, t -> calendar day
  traced.py                 a tree on a traced skeleton: leader, fragment attachment, free pieces dropped, allometric radii
  leaves.py, flowers.py, fruits.py
                            the leaves and flower petals (visuals by the season) and the apples (bud -> flower -> fruit organs, their physics)
  links.py, tree_physics.py, articulated.py, tree_visuals.py, wind.py, usd.py
                            the physics tree: links, joints, the asset, mesh pieces, wind and flutter, USD helpers
  cohorts.py, params.py, request.py, spec.py, cli.py
                            the resolved request and cohort cache, the tree block, the request file, the MCP spec, the command
  pipeline/                 ARGO's row-level grow and physics stages (they import the argo core)
  tools/                    scripts
    tree_complete.py, tree_mesh.py, tree_grow.py
                            what ARGO calls in process (each is also a command): complete a traced tree, mesh one (with its physics asset), grow one
    build_articulated_scene.py  a row of physics trees composed into scene.usd (usd-core only)
    simulate_wind.py            wind through a composed scene: tip motion, contacts, mp4 and metrics
    grow_season.py              a dormant tree file through seasons: key and interpolated trees, meshes, physics assets
  docs/                   TREE_FORMAT.md (the tree file), GROWTH.md (seasons: the bud-fate rule, interpolation, calendar),
                          GENERATION.md (how trees are generated), TREE_PHYSICS.md (how the physics works)
outputs/ltreesim/         the cohort cache at the repository root, created on the first run
```
