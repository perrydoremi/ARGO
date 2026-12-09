"""Tree refinement: the differentiable optimisation of every tree of a row.

``optimise_all`` fits each tree in two stages against the loss of ``refine.TreeRefiner``. The trees run in parallel
processes. Then the gates (``envelope.GATES``) are enforced: a tree whose optimised shape fails one keeps only its
placement, or stays initial when that fails too.

Outputs: ``trees/optimise<tag>/optimise.json``, ``trees/refine<tag>.json`` (the trees: ``trees/refined<tag>/``),
variants ``refined<tag>_<k>``, scene ``t0_plain`` (``t0-img_plain`` for the tag ``_img``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from argo import cameras, config, layers, scene, treefit

from refinement import envelope, refine


log = logging.getLogger("argo.refine")

REFINE_TAG = config.REFINE_TAG           #: the refinement: variants refined_<k>, record trees/refine.json
ASPECTS = {    #: parameter groups of the optimisation (rigid is the placement only, joint is every parameter)
    "rigid": ("yaw_deg", "base_x_m", "base_y_m"),
    "joint": None,
}
STEPS = {"rigid": 25, "joint": 40}    #: Adam steps per group
OPTIMISE_ASPECTS = ("rigid", "joint")      #: the optimisation every tree gets


class TreeState:
    """One tree's optimisation: the refiner and the parameters ``u`` with their loss parts at the start, after the
    placement (``rigid``) and at the end. It also holds whether the optimiser moved the tree and, after ``judge``, its
    gates and status."""

    def __init__(self, refiner: refine.TreeRefiner, u0: torch.Tensor, parts0: dict):
        self.refiner = refiner
        self.parts_start = parts0
        self.u, self.parts = u0.clone(), parts0
        self.u_rigid, self.parts_rigid = None, None
        self.changed = False
        self.gates: dict | None = None
        self.status = ""


class TreeOptimiser:
    def __init__(self, row: str, source: str = "initial", layout_scene: str = "initial_plain", out_dir: Path | None = None,
                 trees: list | None = None, device: str = "cuda", use_3d: bool = True,
                 tag: str = REFINE_TAG, use_depth: bool = True):
        """``tag`` names the refinement: variants ``refined<tag>_<k>``, record ``refine<tag>.json``, working folder
        ``trees/optimise<tag>``, scene ``t0_plain`` or, for the tag ``_img``, ``t0-img_plain``. An ablation variant takes a
        tag of its own. ``use_3d`` keeps the Chamfer term and ``use_depth`` the depth term."""
        self.row, self.source, self.layout_scene, self.device = row, source, layout_scene, device
        self.tag, self.use_depth = config.check_refine_tag(tag), use_depth
        self.layout = json.loads((config.scene_dir(row, layout_scene) / "layout.json").read_text())
        self.fit = treefit.load_fit(row, source)
        self.cams = [c for c in cameras.load(row, layout_scene) if c.get("capture") == config.fit_capture(row)]
        self.cloud = refine.row_cloud(row, self.layout) if use_3d else None
        self.use_3d = use_3d
        self.indices = [t["index"] for t in self.fit["trees"] if trees is None or t["index"] in trees]
        prev = refine.record_path(row, self.tag)     # with ``trees`` (``--only``) the other trees keep their earlier result
        self.prev_records = {t["index"]: t for t in json.loads(prev.read_text())["trees"]} if prev.exists() else {}
        self.out = out_dir or config.row_dir(row) / "trees" / f"optimise{self.tag}"
        self.out.mkdir(parents=True, exist_ok=True)
        self.states: dict = {}

    def state(self, k: int) -> TreeState:
        if k not in self.states:
            ref = refine.TreeRefiner(self.row, k, self.layout, self.fit, self.cams, device=self.device, cloud=self.cloud)
            ref.lambda_depth = refine.LAMBDA_DEPTH if self.use_depth else 0.0
            u0 = ref.env.identity()
            with torch.no_grad():
                _, parts0 = ref.loss(u0, use_chamfer=self._chamfer(ref))
            self.states[k] = TreeState(ref, u0, parts0)
        return self.states[k]

    def _chamfer(self, ref: refine.TreeRefiner) -> bool:
        return bool(self.use_3d and ref.cloud is not None)

    SEEDS = {
        "rigid": {"base_x_m": (-1.0, -0.5, 0.5, 1.0), "base_y_m": (-1.0, -0.5, 0.5, 1.0), "yaw_deg": (-1.0, -0.5, 0.5, 1.0)},
        "joint": {},
    }
    SEED_LR = 0.02
    N_DESCEND = 2

    def refine_one(self, k: int, aspect: str) -> None:
        """Coarse-to-fine on one parameter group. The seeds are scored and the best ``N_DESCEND`` are descended with the other
        groups frozen. The result is applied."""
        st = self.state(k)
        ref = st.refiner
        env = ref.env
        if not ref.views and not self._chamfer(ref):      # nothing to refine against: no view shows it and no cloud points
            return
        mask = torch.zeros(env.n_params, device=env.device, dtype=env.dtype)
        names = ASPECTS[aspect]
        for i, n in enumerate(env.names):
            if names is None or n in names:
                mask[i] = 1.0
        use_chamfer = self._chamfer(ref)
        with torch.no_grad():
            seeds = [st.u.clone(), st.u * (1 - mask)]        # the current parameters, and the group reset
            for n, fracs in self.SEEDS[aspect].items():
                i = env.names.index(n)
                for f in fracs:
                    u = st.u.clone()
                    u[i] = float(np.arctanh(0.999 * f))
                    seeds.append(u)                          # the parameter at a fraction of its bound
            scored = []
            for u in seeds:
                loss, parts = ref.loss(u, use_chamfer=use_chamfer)
                scored.append((float(loss), u, parts))
        scored.sort(key=lambda t: t[0])
        best = scored[0]
        for _, u, _ in scored[: self.N_DESCEND]:
            cand = self._descend_masked(ref, u, mask, STEPS[aspect], use_chamfer)
            if cand[0] < best[0]:
                best = (cand[0], cand[1], cand[2])
        st.u, st.parts, st.changed = best[1].clone(), best[2], True

    def _gates(self, st: TreeState, u: torch.Tensor) -> dict:
        """The gates (``envelope.GATES``) of the tree at parameters ``u`` against the tree the optimisation started from."""
        ref = st.refiner
        return envelope.gates(ref.env.to_tree(ref.env.theta(u)), ref.orig, traced=ref.env.is_traced)

    def _descend_masked(self, ref: refine.TreeRefiner, u: torch.Tensor, mask: torch.Tensor, steps: int, use_chamfer: bool):
        u = u.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=self.SEED_LR)
        with torch.no_grad():
            loss0, parts0 = ref.loss(u, use_chamfer=use_chamfer)
        best = (float(loss0), u.detach().clone(), parts0)
        for _ in range(steps):
            opt.zero_grad()
            loss, parts = ref.loss(u, use_chamfer=use_chamfer)
            if float(loss) < best[0]:           # before the step: this loss belongs to this ``u``
                best = (float(loss), u.detach().clone(), parts)
            loss.backward()
            if not torch.isfinite(u.grad).all():
                break
            u.grad *= mask
            opt.step()
        with torch.no_grad():                   # the last step's result
            loss, parts = ref.loss(u, use_chamfer=use_chamfer)
        return (float(loss), u.detach().clone(), parts) if float(loss) < best[0] else best

    def optimise_one(self, k: int) -> dict:
        """The optimisation of one tree (every aspect of ``OPTIMISE_ASPECTS``). Returns what another process needs to take the
        result over: the final and the placement-only parameters with their loss parts, and whether the tree moved."""
        st = self.state(k)
        for aspect in OPTIMISE_ASPECTS:
            self.refine_one(k, aspect)
            if aspect == "rigid" and st.changed:
                st.u_rigid, st.parts_rigid = st.u.clone(), st.parts
        return {"u": st.u.detach().cpu().tolist(), "parts": st.parts, "changed": st.changed,
                "u_rigid": None if st.u_rigid is None else st.u_rigid.detach().cpu().tolist(), "parts_rigid": st.parts_rigid}

    def judge(self, k: int) -> None:
        """Enforce the gates: a tree whose optimised shape fails one keeps only its placement (the ``rigid`` result, which leaves
        the shape as it was), or stays initial when that fails too."""
        st = self.state(k)
        if not st.changed:
            st.status = "nothing to fit against"
            return
        g = self._gates(st, st.u)
        if not g["failed"]:
            st.gates, st.status = g, "optimised"
            return
        if st.u_rigid is not None:
            gr = self._gates(st, st.u_rigid)
            if not gr["failed"]:
                st.u, st.parts, st.gates = st.u_rigid, st.parts_rigid, gr
                st.status = f"placement only (the optimised shape failed {', '.join(g['failed'])})"
                return
        st.changed, st.gates, st.status = False, g, f"rejected (failed {', '.join(g['failed'])})"

    def optimise_all(self, workers: int | None = None) -> None:
        """The differentiable optimisation of every tree, then the gates. Trees with nothing to fit against stay as they are.
        Writes ``trees/optimise<tag>/optimise.json``.

        The trees are independent, so ``workers`` processes optimise them side by side (about 2 GB of GPU memory each).
        The default is ``ARGO_REFINE_WORKERS``, else up to ``MAX_WORKERS``. The results are those of the sequential run."""
        t0 = time.time()
        workers = optimise_workers(len(self.indices)) if workers is None else max(1, int(workers))
        if workers > 1 and len(self.indices) > 1:
            for k, res in _optimise_in_processes(self, workers).items():
                st = self.state(k)
                as_u = lambda v: None if v is None else torch.tensor(v, device=st.u.device, dtype=st.u.dtype)
                st.u, st.parts, st.changed = as_u(res["u"]), res["parts"], res["changed"]
                st.u_rigid, st.parts_rigid = as_u(res["u_rigid"]), res["parts_rigid"]
        else:
            for k in self.indices:
                self.optimise_one(k)
        for k in self.indices:
            self.judge(k)
        (self.out / "optimise.json").write_text(json.dumps({"seconds": round(time.time() - t0), "workers": workers, "aspects": list(OPTIMISE_ASPECTS), "trees": {
            k: {"status": self.state(k).status, "n_views": len(self.state(k).refiner.views), "before": self.state(k).parts_start,
                "after": self.state(k).parts, "gates_failed": (self.state(k).gates or {}).get("failed", [])} for k in self.indices}}, indent=1))
        n = {s: sum(self.state(k).status.startswith(s) for k in self.indices) for s in ("optimised", "placement only", "rejected")}
        log.info("%s: %d trees optimised, %d kept their placement only, %d rejected by the gates (%.0f s)", self.row, n["optimised"],
                 n["placement only"], n["rejected"], time.time() - t0)

    def finalize(self) -> dict:
        """Mesh the accepted trees into ``refined<tag>_<k>`` and write ``trees/refine<tag>.json``. A tree outside ``trees``
        (``--only``) keeps an earlier run's result. A tree this run did not accept loses its earlier variant."""
        rec = {"row": self.row, "suffix": self.tag, "use_3d": self.use_3d, "use_depth": self.use_depth, "source": self.source, "trees": []}
        for t in self.fit["trees"]:
            k = t["index"]
            if k not in self.indices:
                prev = self.prev_records.get(k)
                rec["trees"].append(dict(prev, status="kept from an earlier run") if prev and prev.get("accepted")
                                    else {"index": k, "accepted": False, "status": "untouched"})
                continue
            st = self.state(k)
            entry = {"index": k, "accepted": st.changed, "status": st.status, "n_views": len(st.refiner.views),
                     "parts_before": st.parts_start, "parts_after": st.parts, "gates": st.gates}
            if st.changed:
                ref = st.refiner
                entry["parameters"] = {n: round(v, 4) for n, v in ref.env.parameters(ref.env.theta(st.u)).items() if abs(v) > 1e-4}
                refine.mesh_variant(self.row, k, ref.env.to_tree(ref.env.theta(st.u)), suffix=self.tag)
            else:
                d = treefit.variants_root(self.row) / f"{refine.variant_prefix(self.tag)}_{k:02d}"
                if d.exists():
                    shutil.rmtree(d)                    # an earlier mesh of this tree
            rec["trees"].append(entry)
        rec["trees"].sort(key=lambda e: e["index"])
        refine.record_path(self.row, self.tag).write_text(json.dumps(rec, indent=1))
        return rec

    def build_scene(self) -> None:
        scene.build_layout(self.row, trees="t0", background=config.PLAIN, refine_tag=self.tag)   # the background comes later
        scene.compose(self.row, config.scene_name("t0", config.PLAIN, refine_tag=self.tag))


# ====================================================================== the optimisation in processes
MAX_WORKERS = 8           #: processes optimising trees side by side (about 2 GB of GPU memory each)
WORKER_THREADS = 4        #: CPU threads of each worker's torch (``ARGO_REFINE_THREADS``). More threads only contend.

_worker: "TreeOptimiser | None" = None


def optimise_workers(n_trees: int) -> int:
    """How many processes optimise the trees: ``ARGO_REFINE_WORKERS``, else ``MAX_WORKERS``, never more than there are trees."""
    env = os.environ.get("ARGO_REFINE_WORKERS")
    return max(1, min(int(env) if env else MAX_WORKERS, n_trees))


def _worker_init(row: str, source: str, layout_scene: str, use_3d: bool, device: str, out_dir: str, counter, threads: int,
                 tag: str = REFINE_TAG, use_depth: bool = True) -> None:
    """One optimiser per worker. On CUDA the workers take the visible GPUs in turn (``cuda:0``, ``cuda:1``, ...)."""
    global _worker
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    torch.set_num_threads(threads)
    if device_is_cuda(device) and torch.cuda.device_count() > 1:
        with counter.get_lock():
            i, counter.value = counter.value, counter.value + 1
        device = f"cuda:{i % torch.cuda.device_count()}"
    _worker = TreeOptimiser(row, source=source, layout_scene=layout_scene, out_dir=Path(out_dir), trees=[], device=device, use_3d=use_3d,
                              tag=tag, use_depth=use_depth)


def _worker_optimise(k: int) -> tuple:
    opt = _worker
    t0 = time.time()
    res = opt.optimise_one(k)
    opt.states.pop(k, None)         # the state is rebuilt in the parent, so its tensors go
    if device_is_cuda(opt.device):
        torch.cuda.empty_cache()
    log.info("%s tree %2d optimised in %.0f s", opt.row, k, time.time() - t0)
    return k, res


def device_is_cuda(device) -> bool:
    return str(device).startswith("cuda")


def _optimise_in_processes(opt: "TreeOptimiser", workers: int) -> dict:
    """``optimise_one`` of every tree of ``opt`` across ``workers`` spawned processes. Each has its own optimiser, and CUDA
    needs spawn."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    threads = int(os.environ.get("ARGO_REFINE_THREADS", WORKER_THREADS))     # the geometry is CPU torch ops: a few cores each
    os.environ["OMP_NUM_THREADS"] = str(threads)
    ctx = multiprocessing.get_context("spawn")
    init = (opt.row, opt.source, opt.layout_scene, opt.use_3d, opt.device, str(opt.out / "workers"), ctx.Value("i", 0), threads,
            opt.tag, opt.use_depth)
    log.info("%s: optimising %d trees in %d processes", opt.row, len(opt.indices), workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init, initargs=init) as pool:
        return dict(pool.map(_worker_optimise, opt.indices))


# ====================================================================== driver


def run(row: str, trees: list | None = None, source: str = "initial", device: str = "cuda", use_3d: bool = True, tag: str = REFINE_TAG,
        use_depth: bool = True) -> dict:
    """The refinement stage: the differentiable optimisation of every tree, then the meshes, the record and the scene
    ``t0_plain`` (``t0-img_plain`` for the tag ``_img``). ``tag``, ``use_3d`` and ``use_depth`` are the ablation switches (``TreeOptimiser``)."""
    layers.ensure(row, None)    # the image layers (posts, wires) the tree targets leave out: they must exist before the first target
    opt = TreeOptimiser(row, source=source, trees=trees, device=device, use_3d=use_3d, tag=tag, use_depth=use_depth)
    opt.optimise_all()
    rec = opt.finalize()
    opt.build_scene()
    out = {"row": row, "tag": tag, "use_3d": use_3d, "use_depth": use_depth, "n_changed": sum(1 for t in rec["trees"] if t["index"] in opt.indices and t.get("accepted"))}
    (opt.out / "refine.json").write_text(json.dumps(out, indent=1))
    log.info("%s: refinement%s: %d of %d trees changed by the optimiser", row, tag, out["n_changed"], len(opt.indices))
    return out
