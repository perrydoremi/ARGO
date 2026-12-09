"""Command line: ``python -m argo.cli <stage> --input o-sunny_row1``.

``all`` builds the final scene ``scenes/t0_default/``: recon, reason, scene --init, refine, background (default mode),
tune. Every other stage is its own command. All outputs are under ``outputs/<row>/``. Each agent's transcripts, the
images it saw and its verdicts are in ``agents/<agent>/`` there. Stages and outputs:

  recon       recon/                   poses (sfm/), stereo depth (stereo/), fused cloud (fused/), the cameras in the row
                                       frame (cameras.json) and the cloud's projections into them (depth_pc_fs/).
                                       --all-frames also localises the frames the SfM skipped
  reason      recon/fused/layout.json  the foreground agent: posts, trees and wires labelled, the metric scale, and
                                       every tree's initial axial tree (recon/trees/col_<id>/)
  scene       scenes/<scene>/          --init writes trees/initial.json and builds initial_plain. --trees and
                                       --background build any other scene
  refine      trees/refine.json        tree refinement, the differentiable optimisation of every tree. Builds t0_plain
  background  background/<name>.json   the background agent: --mode default reasons and measures the terrain, ground
                                       texture, sky map and sun from the frames. --mode generative --request "..."
                                       chooses a sky, ground materials and sun from the library
  tune        scenes/t0_default/       the materials-and-lighting agent: the bark and ground materials extracted with
                                       Material Palette, then the scene's materials and lighting tuned by comparing
                                       renders with the frames (appearance.json)
  grow        trees/grown_t<t>.json    every refined tree grown to --time, and the scene t<t>_<background> built
  render      scenes/<scene>/renders/  Isaac Sim renders from the scene's cameras
  physics     scenes/<scene>/evaluate/ the physics check (physics.json) on the scene's articulated copy,
                                       scenes/<scene>/<scene>_physics/, built when missing

A scene is its trees and its background, ``scenes/<trees>_<background>/`` (``t0_default``, ``t2_spring``). The trees are
``initial`` (the initial simulated trees) or a time step of the growth: ``t0`` (the refined dormant trees), ``t1`` bud
break, ``t2`` bloom, ``t3`` harvest, ``t4`` dormant again, or any fraction between. The background is ``plain`` (a grey
ground under Isaac Sim's default lights), ``default`` (reasoned from the input images) or a generated record's name.
render, tune and physics take ``--scene`` (default ``t0_default``).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from argo import config, gpus

STAGES = ("recon", "reason", "scene", "refine", "background", "tune", "grow", "render", "physics")

# all: the stages that build the final scene of one row, in order, with their options
PIPELINE = (
    ("recon", {}),
    ("reason", {}),
    ("scene", {"init": True}),
    ("refine", {}),
    ("background", {"mode": config.DEFAULT}),
    ("tune", {"scene": config.FINAL_SCENE}),
)


def run_stage(stage: str, row: str, args) -> None:
    log = logging.getLogger("argo")
    if stage == "recon":
        from reconstruction import recon
        capture = config.fit_capture(row)
        if not config.capture_frames(capture).is_dir():
            log.warning("%s: no frames for capture %s at %s; skipped", row, capture, config.capture_frames(capture))
        else:
            before = recon._products(capture)
            recon.ensure(capture, force=args.force)
            redone = args.force or not all(before[k] for k in recon.STAGES)
            if redone or not (config.recon_dir(capture) / "cameras.json").exists():
                recon.views(capture, force=args.force)      # the cameras and the cloud's projections, at the given or the rough scale
            if args.all_frames:
                recon.register_all_frames(capture, force=args.force)
    elif stage == "reason":
        capture = config.fit_capture(row)
        from reasoning.foreground import agent as foreground
        from reconstruction import recon
        if args.force or not recon._products(capture)["layout"]:      # missing, or older than the fused cloud
            foreground.run(capture, attempts=args.attempts, model=args.model or foreground.vlm.DEFAULT_MODEL, force=args.force)
    elif stage == "background":
        from reasoning.background import measure as background
        from reasoning.background import agent as background_agent, generative
        if args.mode == config.DEFAULT:
            done = config.agent_dir(row, "background") / "agent.json"     # written when the agent finished, not at its first measurement
            if args.force or background.load(row) is None or not config.is_fresh(done, config.recon_dir(config.fit_capture(row)) / "fused" / "layout.json"):
                background_agent.run(row, attempts=args.attempts, model=args.model or background_agent.vlm.DEFAULT_MODEL)
        else:
            if not args.request:
                raise SystemExit("background --mode generative needs --request (and --name)")
            name = config.check_generative_name(args.name or "".join(ch if ch.isalnum() else "_" for ch in args.request.lower())[:24].strip("_"))
            if args.force or background.load(row, name) is None:
                generative.run(row, name, args.request, attempts=args.attempts, model=args.model or generative.vlm.DEFAULT_MODEL,
                               refine_tag=args.refine_tag)
    elif stage == "refine":
        from refinement import optimise as tree_optimise
        if (args.no_3d or args.no_depth) and not args.refine_tag:
            raise SystemExit("refine --no-3d / --no-depth is an ablation variant: give it a --refine-tag (e.g. _mask), so it never replaces the main refinement")
        done = config.row_dir(row) / "trees" / f"refine{args.refine_tag}.json"       # the stage's record: redone with --force or --only, or when the layout is newer
        if args.force or args.only or not config.is_fresh(done, config.recon_dir(config.fit_capture(row)) / "fused" / "layout.json"):
            tree_optimise.run(row, trees=args.only, use_3d=not args.no_3d, tag=args.refine_tag, use_depth=not args.no_depth)
        else:
            log.info("%s: refinement kept (%s exists; --force redoes it)", row, done.relative_to(config.row_dir(row)))
    elif stage == "tune":
        from ml_tuning import agent as tune
        tune.run(row, scene_name=args.scene or config.FINAL_SCENE, attempts=args.attempts, model=args.model or tune.vlm.DEFAULT_MODEL, force=args.force)
    elif stage == "grow":
        from ltreesim.pipeline import grow
        from argo import scene
        grown = grow.grow_row(row, time=args.time, num_apples=args.num_apples, refine_tag=args.refine_tag, trees=args.only, force=args.force)
        name = scene.make(row, trees=f"t{grown['t']:g}", background=args.background, refine_tag=args.refine_tag,
                          n_background=args.background_rows, attempts=args.attempts, model=args.model, force=args.force)
        log.info("%s: scene %s (t=%g, %s)", row, name, grown["t"], grown["stage_name"])
    elif stage == "scene":
        from argo import scene
        trees, choice = args.trees, args.background
        if args.init:
            from ml_tuning import material
            from argo import treefit
            treefit.initial_list(row)
            layout = scene.build_layout(row, trees="initial", background=config.PLAIN, n_background=args.background_rows)
            scene.compose(row, layout["scene"])
            material.check_bark_inputs(row, layout["scene"])      # fail here, not at tune, when no photographed trunk can give the bark
        else:
            scene.make(row, trees=trees, background=choice, refine_tag=args.refine_tag, n_background=args.background_rows,
                       attempts=args.attempts, model=args.model, force=args.force)
    elif stage == "render":
        from argo import render
        render.render(row, kinds=args.kinds, captures=args.captures, names=args.names, every=args.every,
                      size=tuple(args.size), subframes=args.subframes, renderer=args.renderer,
                      force=args.force, max_renders=args.max_renders, scene=args.scene or config.FINAL_SCENE, camera=args.camera,
                      all_frames=args.all_frames)
    elif stage == "physics":
        from ltreesim.pipeline import physics
        physics.check(row, scene=args.scene or config.FINAL_SCENE, steps=args.physics_steps, force=args.force)
    else:
        raise ValueError(stage)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="argo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ("all",))
    ap.add_argument("--input", dest="row", metavar="NAME", action="append", help="a name in inputs.toml (repeatable; default all of them)")
    ap.add_argument("--force", action="store_true", help="recompute cached outputs of the stage")
    ap.add_argument("--gpus", default=None, metavar="IDS", help="the GPUs every stage runs on: comma-separated ids as nvidia-smi lists them (default ARGO_GPUS, else every GPU)")
    ap.add_argument("--attempts", type=int, default=2, help="reason/background/tune: generator / verifier attempts of an agent")
    ap.add_argument("--mode", default=config.DEFAULT, choices=[config.DEFAULT, "generative"], help="background: default (reasoned from the input images), or generative (to --request, from the library)")
    ap.add_argument("--request", default=None, help="background --mode generative: the season, weather, time of day or anything else the background should show")
    ap.add_argument("--name", default=None, help="background --mode generative: the record's name (background/<name>.json; default from the request)")
    ap.add_argument("--background", default="auto", help="scene: the background the scene stands on: default (reasoned from the input images), a generated record's name, plain "
                                                         "(a grey ground under Isaac Sim's default lights), or auto (default; for trees grown into a season, that season's generated background)")
    ap.add_argument("--model", default=None, help="agent: the VLM (default claude-opus-5-5, or ARGO_VLM_MODEL)")
    ap.add_argument("--scene", default=None, help="render/tune/physics: the scene under scenes/ (default t0_default; physics checks the scene's articulated copy <scene>_physics, built when missing)")
    ap.add_argument("--trees", default="t0", help="scene: the trees of the scene: initial, or a time step of the growth: t0 (the refined dormant trees, the default), t1 bud break, t2 bloom, t3 harvest, t4 dormant again, or any fraction such as t1.5")
    ap.add_argument("--refine-tag", default=config.REFINE_TAG, help="refine/scene/grow: the refinement's name (refine<tag>.json, refined<tag>_<k>); ablations use another")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="refine/grow: only these tree indices (default all)")
    ap.add_argument("--background-rows", type=int, default=3, help="scene: copies of the row placed behind it")
    ap.add_argument("--init", action="store_true", help="scene: the initial scene initial_plain: the layout's initial simulated trees (trees/initial.json) on the plain ground and sky")
    ap.add_argument("--no-3d", action="store_true", help="refine: no Chamfer (point-cloud) term; the photographs alone judge the trees")
    ap.add_argument("--no-depth", action="store_true", help="refine: no depth term in the joint refinement (ablation)")
    ap.add_argument("--time", default="t2", help="grow: the time to grow the trees to and build the scene of: t1 bud break, t2 bloom, t3 harvest, t4 dormant again, "
                                                "or any fraction such as t1.8 (default t2)")
    ap.add_argument("--num-apples", dest="num_apples", type=int, default=None,
                    help="grow: apples per tree the crop is thinned to (default: the growth rule's balance, no thinning); ignored before bloom (t < 2), "
                         "when no fruit exists yet")
    ap.add_argument("--physics-steps", type=int, default=None, help="physics: updates to simulate (default: scenesim/config.json)")
    ap.add_argument("--kinds", nargs="+", default=["frame", "rectified"], help="render: camera kinds")
    ap.add_argument("--all-frames", action="store_true", help="recon: localise the frames the SfM skipped (FRAME_STEP) in the model; "
                                                             "render: render those frames too (kind frame_eval, cameras_all.json)")
    ap.add_argument("--camera", default=None, choices=["zedx_mini", "zedx_mini_4mm"], help="render: a stereo camera on the filmed poses instead of the filmed camera (left and right views, renders_<camera>/)")
    ap.add_argument("--captures", nargs="+", default=None, help="render: only cameras of these captures")
    ap.add_argument("--names", nargs="*", default=None, help="render: only these camera names")
    ap.add_argument("--every", type=int, default=1, help="render: every n-th camera")
    ap.add_argument("--max-renders", type=int, default=0, help="render: stop after this many images (0 = all)")
    ap.add_argument("--size", type=int, nargs=2, default=[600, 960], help="render: resolution (W H)")
    ap.add_argument("--subframes", type=int, default=32, help="render: RTX subframes per image")
    ap.add_argument("--renderer", default="RayTracedLighting", choices=["RayTracedLighting", "PathTracing"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.gpus:
        os.environ["ARGO_GPUS"] = args.gpus
    try:
        assigned = gpus.assign()
    except ValueError as exc:
        ap.error(str(exc))
    if assigned:
        logging.getLogger("argo").info("running on GPUs %s", assigned)
    unknown = [r for r in (args.row or []) if r not in config.ROWS]
    if unknown:
        ap.error(f"unknown input(s) {unknown}: add them to {config.INPUTS_FILE} (inputs there: {', '.join(config.ROWS)})")
    rows = args.row or list(config.ROWS)
    for row in rows:
        if args.stage == "all":
            for stage, options in PIPELINE:
                step = argparse.Namespace(**{**vars(args), **options})
                run_stage(stage, row, step)
            logging.getLogger("argo").info("%s: final scene %s saved", row, config.scene_dir(row, config.FINAL_SCENE))
        else:
            run_stage(args.stage, row, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
