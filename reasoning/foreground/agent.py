"""The foreground agent.

``reconstruction.layout`` measures the candidates in the fused cloud and decides nothing. The generator, a VLM with the
``TOOLS`` below, labels them (post, anchor, tree, other) and sets the metric scale (from the labelled posts, or from a
value), the wires and the irrigation line. It has every tree traced (``treebuild``) and reviews the initial simulated
trees. ``run`` is the generator-verifier loop. It keeps the best of ``ATTEMPTS`` attempts.

Writes ``fused/layout.json``, ``sfm/frame.json``, ``cameras.json``, ``fused/cloud.ply`` and
``trees/col_<id>/request.json`` under ``outputs/<row>/recon/``. Its sessions go to ``outputs/<row>/agents/foreground/``.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from argo import config, treefile

from reasoning.foreground import treebuild
from argo import vlm

log = logging.getLogger("argo.agent.foreground")

ATTEMPTS = 2    #: generator / verifier attempts
MAX_ROUNDS = vlm.MAX_ROUNDS
CROP_H = 360    #: height of the photo crops shown to the agent (px)
CROPS_PER_SHEET = 8    #: crops per contact sheet
LABELS = ("post", "anchor", "tree", "other")    #: the labels a column or segment can get
COLOUR = {"post": (255, 255, 255), "anchor": (0, 220, 255), "tree": (0, 220, 0), "wire": (255, 255, 0), "pipe": (255, 0, 255), "candidate": (160, 160, 160)}

TOOLS = [
    {"name": "render", "description": "The current layout drawn into n photographs spread along the walk (posts white, anchors yellow, trees green: their traced branches once traced, a trunk line before; wires cyan, the irrigation line magenta; unlabelled columns and grey segments are not drawn; every object numbered at its base) plus a top view and a side view of the point cloud with every column and segment numbered (grey = unlabelled), and the layout summary. Use it first, and after every change.",
     "input_schema": {"type": "object", "properties": {"n": {"type": "integer", "default": 4, "minimum": 2, "maximum": 6}}}},
    {"name": "objects", "description": "Every column of the row band and every grey segment with its measurements (x along the row, height or top, radius, how constant the radius is, tilt, colour saturation: grey < 0.08, branchiness, a geometric hint for segments) and a photo crop of each with its axis drawn, numbered. Columns are ids below 1000, grey segments 1000 and up.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "set_category", "description": "Label objects by id: post (a trellis post: straight, uniform, no branches, usually grey or treated wood; a wire or a brace meets it), tree (a trunk: bark, branches), other (not an object: a person, a tool, a duplicate of a neighbour, noise). A grey segment (id 1000+) can be anchor (a leaning end post or brace) or other. Unlabelled objects count as other. Call again to correct.",
     "input_schema": {"type": "object", "properties": {"categories": {"type": "object", "additionalProperties": {"type": "string", "enum": list(LABELS)}}}, "required": ["categories"]}},
    {"name": "add", "description": "Add a column the measurement missed at x metres along the row (read x off the top or side view or from a neighbour), snapped to the nearest stack of points, with its category. Returns its measurements and crop.",
     "input_schema": {"type": "object", "properties": {"category": {"type": "string", "enum": ["post", "tree"]}, "x_m": {"type": "number"}}, "required": ["category", "x_m"]}},
    {"name": "move", "description": "Move a column to x metres along the row (snapped to the nearest stack of points) and re-measure it there; its id and category stay.",
     "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}, "x_m": {"type": "number"}}, "required": ["id", "x_m"]}},
    {"name": "set_scale", "description": "Set the metric scale (required before trace_trees unless a scale is given for this input): source=posts uses the labelled posts' measured height and the known post height (metres above ground, from inputs.toml; fixed); source=value uses metres_per_unit you give (a capture without posts: from a known tree spacing or a measured distance). Re-measures everything at that scale.",
     "input_schema": {"type": "object", "properties": {"source": {"type": "string", "enum": ["posts", "value"]}, "metres_per_unit": {"type": "number"}}, "required": ["source"]}},
    {"name": "wires", "description": "The height histogram of the row-line points between the trees and posts (an image) and its peaks as candidate wire heights. You choose which are wires.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "set_wires", "description": "The wire heights (metres) to keep; an empty list for a row without wires.",
     "input_schema": {"type": "object", "properties": {"heights_m": {"type": "array", "items": {"type": "number"}}}, "required": ["heights_m"]}},
    {"name": "pipe", "description": "The candidate irrigation line: the densest horizontal line of points on the row line between 0.2 and 0.65 m, with its height, span and point count, and a side-view crop. You decide whether it is a pipe.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "set_pipe", "description": "The irrigation line's height in metres, or null for none.",
     "input_schema": {"type": "object", "properties": {"z_m": {"type": ["number", "null"]}}, "required": ["z_m"]}},
    {"name": "trace_trees", "description": "Measure every column labelled tree: its skeleton traced through its points of the cloud, pieces bridged where the photographs show wood, completed (fragments attached to the tree, pieces with no junction dropped, pipe-model radii, the leader extended to the tree's height). Needs the scale set and the posts labelled (the trellis is cut out of the cloud first). About 2 s per tree. Run it again after changing trees or posts.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "trees", "description": "Review the initial simulated trees: for each (or the ids given), a photo crop with the traced skeleton drawn, its statistics (height, branches, bridged and dropped pieces, leader extension) and the request derived from it for the L-TreeSim generator (mature_height_m, branches_per_tree, child_levels, branch lengths).",
     "input_schema": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}}}},
    {"name": "set_tree", "description": "Edit a tree's generator request or verdict: mature_height_m, branches_per_tree ([min, max]), child_levels, branch_length_scale ([min, max] relative to the traced median), note (what the photographs show that the tracing missed or invented), and traced=false when the traced skeleton is not this tree at all (it is then left out of the scene; the request still describes the tree).",
     "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}, "mature_height_m": {"type": "number"}, "branches_per_tree": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                                                       "child_levels": {"type": "integer"}, "branch_length_scale": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                                                       "note": {"type": "string"}, "traced": {"type": "boolean"}}, "required": ["id"]}},
    {"name": "end", "description": "Finish and write the layout. Refused until the scale is set, the trees are traced for the current decisions and render ran on them.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]

SYSTEM = """You build the layout of an orchard row from a point cloud reconstructed from photographs walked along the row, and review every tree traced in it. Nothing is decided for you: the measurements give you candidates (every vertical column of the row band, every straight grey segment, histogram peaks) with numbers, and the photographs; you decide what each thing is.

The layout: trellis posts (upright, straight, uniform poles, grey or treated wood, a wire or a brace meets them), anchors (leaning end posts or braces, among the grey segments), trees (a trunk with bark and branches: one tree is one column; two columns within 0.6 m are usually the same trunk, label one other), wires (heights), the irrigation line, and the metric scale (from the labelled posts and the known post height, or a value you give). The measurement cannot tell a grey trunk from a post, a person from a trunk, or whether a histogram peak is a wire; you can.

Workflow: render; objects; set_category for every column and segment that is something (others count as other; add what the measurement missed, move what stands beside its trunk); set_scale (posts when you labelled posts); check the post tops against the known post height and the camera height (1 to 2.5 m for a hand-held or rig camera); wires then set_wires; pipe then set_pipe; trace_trees; render and read it (a white line on a bark trunk with branches is a post that should be a tree; a green skeleton on a straight pole is a tree that should be a post; a skeleton standing beside every trunk means a wrong scale or row line); trees and review them (set_tree where the traced skeleton is not the tree, or where the request should differ from what was measured: a crown the cloud lost, branches the stereo invented); end with a summary stating the posts, the scale and its source, the tree count and what you changed, the wires and the pipe."""


class ForegroundAgent:
    def __init__(self, capture: str, out_dir: Path | None = None, model: str = vlm.DEFAULT_MODEL, force: bool = False):
        config.setup_reconstruction()
        from reconstruction import layout, sfm
        self.lo, self.sfm = layout, sfm
        self.capture, self.model_name = capture, model
        spec = config.input_of(capture)
        self.hyp = layout.hypotheses({"post_height_m": spec["post_height_m"], "scale_m_per_unit": spec.get("scale_m_per_unit")})
        self.st = layout.prepare(capture, self.hyp)
        self.dec = layout.measure(self.st, self.hyp)
        self.scale_set = self.dec["scale_source"] == "given"
        self.scale0 = self.dec["scale"]
        if force:       # a redone reconstruction: every tree built so far is deleted and rebuilt
            treebuild.remove(capture)
        self.cams = treebuild.views(capture, self.st, self.dec, force=force)
        self.trees_meta: dict = {}
        self.requests: dict = {}
        self._tree_cache: dict = {}
        self.decision_rev, self.checked_rev, self.trees_rev = 0, -1, -1
        self.last_render: dict | None = None
        self.out = out_dir or config.agent_dir(config.row_of(capture), "foreground")
        self.out.mkdir(parents=True, exist_ok=True)
        self.attempt_dir = self.out
        self.K, _ = sfm.intrinsics(self.st["model"]["camera"])
        self.frames = config.recon_dir(capture) / "frames_half"

    # ------------------------------------------------------------------ state
    @property
    def s(self) -> float:
        return self.dec["scale"]

    @property
    def labels(self) -> dict:
        return self.dec["labels"]

    def layout(self) -> dict:
        return self.lo.assemble(self.st, self.dec, self.hyp)

    def _profile(self, oid: int):
        return next((p for p in self.st["profiles"] if p["id"] == oid), None)

    def _posts(self) -> list:
        return [p for p in self.st["profiles"] if self.labels.get(p["id"]) == "post"]

    def _trunks_u(self) -> list:
        return [p["x_u"] + p["base_xy_m"][0] / self.s for p in self.st["profiles"] if self.labels.get(p["id"]) == "tree"]

    def _changed(self, posts_changed: bool = False) -> str:
        """After a decision: the post tops re-measured when the posts changed (the scale stays until set_scale)."""
        self.decision_rev += 1
        if posts_changed:
            self.lo.rescale(self.st, self.s, self.labels)
        return ""

    def _set_scale(self, scale: float, src: str) -> str:
        """A new scale: the columns re-measured, the cameras and projections redone, the wires re-detected (or the
        agent's wire heights scaled along)."""
        old = self.s
        self.lo.rescale(self.st, scale, self.labels)
        self.dec["scale"], self.dec["scale_source"] = scale, src
        if abs(scale / self.scale0 - 1.0) > treebuild.SCALE_TOL:
            self.cams = treebuild.views(self.capture, self.st, self.dec, force=True)
            self.scale0 = scale
        if self.dec.get("pipe"):           # every height the agent set follows the scale
            self.dec["pipe"] = dict(self.dec["pipe"], z_m=self.dec["pipe"]["z_m"] * scale / old)
        for req in self.requests.values():
            if req.get("mature_height_m"):
                req["mature_height_m"] = float(req["mature_height_m"]) * scale / old
        if self.dec.get("wires_set"):
            self.dec["wires"] = [dict(w, z_m=w["z_m"] * scale / old) for w in self.dec["wires"]]
        else:
            self.dec["wires"] = self.lo.detect_wires(self.st["P"], self._trunks_u(), self._posts(), self.st["y_row_u"], scale, self.hyp)
        return (f"; scale now {scale:.4f} m/unit ({src}), camera height {self.st['frame']['camera_height_units'] * scale:.2f} m, "
                f"wires {[round(w['z_m'], 2) for w in self.dec['wires']]} m")

    # ------------------------------------------------------------------ geometry
    def _unstraighten(self, X: np.ndarray) -> np.ndarray:
        """Unbent row-frame points (units) back in the bowed frame of the SfM cameras (the inverse of ``geometry.unbend``)."""
        from reconstruction.geometry import bend_back
        return bend_back(X, self.st["straighten"])

    def _cam_x_u(self) -> np.ndarray:
        """The cameras' positions along the unbent row (units)."""
        from reconstruction.geometry import unbend
        fr = self.st["frame"]
        C = self.st["model"]["C"] @ np.asarray(fr["R"]).T + np.asarray(fr["t"])
        return unbend(C, self.st["straighten"])[:, 0]

    def project(self, X_u: np.ndarray, i: int):
        """Pixels (u, v, depth) of straightened row-frame points (units) in camera ``i`` of the model."""
        fr, model = self.st["frame"], self.st["model"]
        X_sfm = (self._unstraighten(np.atleast_2d(X_u)) - np.asarray(fr["t"])) @ np.asarray(fr["R"])
        x = (X_sfm - model["C"][i]) @ np.asarray(model["R"][i]).T
        z = x[:, 2]
        u = self.K[0, 0] * x[:, 0] / np.where(z > 1e-6, z, 1e-6) + self.K[0, 2]
        v = self.K[1, 1] * x[:, 1] / np.where(z > 1e-6, z, 1e-6) + self.K[1, 2]
        return u, v, z

    def _to_u(self, X_m: np.ndarray) -> np.ndarray:
        """Metric straightened points (x along, y across from the row line, z) -> units."""
        X = np.atleast_2d(np.asarray(X_m, float)) / self.s
        X[:, 1] += self.st["y_row_u"]
        return X

    def _photo(self, i: int):
        return cv2.imread(str(self.frames / (Path(self.st["model"]["names"][i]).stem + ".jpg")))

    def _nearest_cam(self, x_u: float, offset_u: float = 0.0) -> int:
        return int(np.argmin(np.abs(self._cam_x_u() - (x_u + offset_u))))

    def _axis_m(self, obj: dict, n: int = 12) -> np.ndarray:
        """The object's axis in metres: a segment's base to top, a tree's trunk from the ground to its height."""
        if "top" in obj:
            a, b = np.asarray(obj["base"], float), np.asarray(obj["top"], float)
        else:
            a = np.array([obj["x_m"], obj["y_m"], obj.get("z_ground_m", 0.0)]); b = a + np.array([0.0, 0.0, obj["height_m"]])
        return a[None, :] + np.linspace(0.0, 1.0, n)[:, None] * (b - a)[None, :]

    def _column_axis_m(self, p: dict, n: int = 12) -> np.ndarray:
        x, y = p["x_u"] * self.s + p["base_xy_m"][0], p["base_xy_m"][1]
        top = max(p.get("post_top_m") or p["top_contig_m"], 0.5)
        return np.c_[np.full(n, x), np.full(n, y), np.linspace(0.0, top, n)]

    def _tree(self, oid: int):
        """The initial simulated tree of column ``oid`` (None while it has none)."""
        info = self.trees_meta.get(oid)
        if not info:
            return None
        if oid not in self._tree_cache:
            self._tree_cache[oid] = treefile.Tree.load(info["tree"])
        return self._tree_cache[oid]

    # ------------------------------------------------------------------ the objects of the layout
    def _objects(self, lay: dict) -> list:
        objs = [dict(p, category="post") for p in lay["posts"]] + [dict(a, category="anchor") for a in lay["anchors"]] + [dict(t, category="tree") for t in lay["trees"]]
        anchor_ids = {a["id"] for a in lay["anchors"]}
        for q in self.lo.segments_m(self.st, self.s):      # grey segments the agent has not labelled: candidates
            if q["id"] not in anchor_ids:
                objs.append({"id": q["id"], "category": "candidate", "x_m": float(q["base"][0]), "y_m": float(q["base"][1]), "base": q["base"], "top": q["top"],
                             "length_m": q["length_m"], "radius_m": q["radius_m"], "tilt_deg": q["tilt_deg"], "kind_hint": q["kind_hint"], "n_points": q["n_points"]})
        for p in self.st["profiles"]:
            if self.labels.get(p["id"], "other") == "other":
                objs.append({"id": p["id"], "category": "candidate" if p["id"] not in self.labels else "other", "x_m": p["x_u"] * self.s + p["base_xy_m"][0], "y_m": p["base_xy_m"][1],
                             "top_m": p["top_contig_m"], "radius_m": p["radius_med_m"], "saturation": p["saturation"], "n_points": p["n_core"]})
        return sorted(objs, key=lambda o: o["x_m"])

    # ------------------------------------------------------------------ views
    def _draw_layout(self, img: np.ndarray, lay: dict, i: int) -> None:
        H, W = img.shape[:2]
        f = self.K[0, 0]

        def line(a_m, b_m, color, width_m=None, width=2):
            u, v, z = self.project(self._to_u(np.array([a_m, b_m])), i)
            if (z > 0.3).all() and all(-W < uu < 2 * W for uu in u):
                w = width if width_m is None else int(np.clip(f * width_m / max(z.mean(), 0.5), 2, 12))
                cv2.line(img, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), color, w)
                return int(u[0]), int(v[0]), z[0]
            return None

        def label(pt, text, color):
            if pt and 0 <= pt[0] < W and 0 <= pt[1] < H:
                cv2.putText(img, text, (pt[0] + 4, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(img, text, (pt[0] + 4, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        xs = np.linspace(self.st["P"][:, 0].min() * self.s, self.st["P"][:, 0].max() * self.s, 80)
        for w in lay["wires"]:
            for k in range(len(xs) - 1):
                line([xs[k], 0.0, w["z_m"]], [xs[k + 1], 0.0, w["z_m"]], COLOUR["wire"], width=1)
        if lay.get("pipe"):
            for k in range(len(xs) - 1):
                line([xs[k], 0.0, lay["pipe"]["z_m"]], [xs[k + 1], 0.0, lay["pipe"]["z_m"]], COLOUR["pipe"], width=1)
        for t in lay["trees"]:
            a = [t["x_m"], t["y_m"], t.get("z_ground_m", 0.0)]; b = [t["x_m"], t["y_m"], t.get("z_ground_m", 0.0) + t["height_m"]]
            tree = self._tree(t["id"])
            if tree is not None:        # the traced branches, in the tree's local frame at its foot
                foot = np.array([t["x_m"], t["y_m"], 0.0])
                for k in tree.woody():
                    Pk = tree.pts(k) + foot
                    u, v, z = self.project(self._to_u(Pk), i)
                    if (z > 0.3).all() and (np.abs(u) < 3 * W).all():
                        cv2.polylines(img, [np.c_[u, v].astype(np.int32)], False, COLOUR["tree"], 2 if k == 0 else 1)
                u, v, z = self.project(self._to_u(np.array([a])), i)
                pt = (int(u[0]), int(v[0]), z[0]) if z[0] > 0.3 and -W < u[0] < 2 * W else None
            else:
                pt = line(a, b, COLOUR["tree"], width=2)
                r = t.get("canopy_radius_m", 0.0)
                line([t["x_m"] - r, t["y_m"], b[2]], [t["x_m"] + r, t["y_m"], b[2]], COLOUR["tree"], width=1)
            label(pt, str(t["id"]), COLOUR["tree"])
        for a in lay["anchors"]:
            label(line(a["base"], a["top"], COLOUR["anchor"], width_m=2 * a["radius_m"]), str(a["id"]), COLOUR["anchor"])
        for p in lay["posts"]:
            label(line(p["base"], p["top"], COLOUR["post"], width_m=2 * p["radius_m"]), str(p["id"]), COLOUR["post"])

    def _cloud_views(self, lay: dict, tag: str) -> list:
        P, s = self.st["P"], self.s
        x, y, z = P[:, 0] * s, (P[:, 1] - self.st["y_row_u"]) * s, P[:, 2] * s
        x0, x1 = x.min(), x.max()
        objs = self._objects(lay)
        out = []
        for name, a, b, lo, hi, sel, res in (("top", x, y, -3.0, 8.0, z > 0.2, 0.05), ("side", x, z, -0.3, 4.5, np.abs(y) < 0.6, 0.025)):
            W = int((x1 - x0) / res) + 1
            H = int((hi - lo) / res) + 1
            img = np.zeros((H, W), np.float32)
            i = ((a[sel] - x0) / res).astype(int); j = ((b[sel] - lo) / res).astype(int)
            ok = (j >= 0) & (j < H) & (i >= 0) & (i < W)
            np.add.at(img, (j[ok], i[ok]), 1.0)
            img = np.log1p(img); img = (255 * img / max(img.max(), 1e-6)).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = cv2.flip(img, 0)          # z (or y) up: rows from the bottom

            def rr(val):
                return H - 1 - int((val - lo) / res)
            if name == "top":
                cv2.line(img, (0, rr(0.0)), (W - 1, rr(0.0)), (0, 180, 255), 1)
            for o in objs:
                col = COLOUR.get(o["category"], (160, 160, 160))
                c = int((o["x_m"] - x0) / res)
                if name == "top":
                    r = rr(o["y_m"])
                    cv2.circle(img, (c, r), 5, col, 1)
                elif "top" in o:
                    cv2.line(img, (int((o["base"][0] - x0) / res), rr(o["base"][2])), (int((o["top"][0] - x0) / res), rr(o["top"][2])), col, 1)
                    r = rr(o["base"][2])
                else:
                    top = o.get("height_m") or o.get("top_m") or 0.3
                    cv2.line(img, (c, rr(0.0)), (c, rr(top)), col, 1)
                    r = rr(0.0)
                cv2.putText(img, str(o["id"]), (c - 8, min(r + 14, H - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            if name == "side" and W > 1400:
                half = W // 2
                img = np.concatenate([img[:, :half], np.full((8, half, 3), 90, np.uint8), img[:, half:2 * half]], axis=0)
            cv2.putText(img, f"{name} view: x along the row ({x0:.0f} to {x1:.0f} m){', in two strips' if name == 'side' and W > 1400 else ''}; "
                        f"{'y across (camera side at the bottom, row line orange)' if name == 'top' else 'z up'}; posts white, anchors yellow, trees green, other grey; numbers = ids",
                        (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            path = self.attempt_dir / f"{tag}_{name}.png"
            cv2.imwrite(str(path), img)
            out.append((f"{name} view of the cloud with the layout's objects", path))
        return out

    def _summary(self, lay: dict) -> dict:
        trees = lay["trees"]
        sp = np.diff(sorted(t["x_m"] for t in trees)) if len(trees) > 1 else np.array([0.0])
        return {"scale_m_per_unit": round(self.s, 4), "scale_source": lay["scale_source"], "scale_set": self.scale_set, "camera_height_m": round(lay["camera_height_m"], 2),
                "posts": len(lay["posts"]), "post_tops_m": [round(p["top_m"], 2) for p in lay["posts"]], "post_height_known_m": self.hyp["post_height_m"],
                "anchors": len(lay["anchors"]), "trees": len(trees), "trees_traced": sum(1 for t in trees if self.trees_meta.get(t["id"])),
                "trees_discarded": sorted(k for k, r in self.requests.items() if r.get("traced") is False),
                "tree_heights_m": [round(min(t["height_m"] for t in trees), 2), round(max(t["height_m"] for t in trees), 2)] if trees else None,
                "tree_spacing_median_m": round(float(np.median(sp)), 2), "wires_m": [round(w["z_m"], 2) for w in lay["wires"]], "wires_set": bool(self.dec.get("wires_set")),
                "pipe_m": round(lay["pipe"]["z_m"], 2) if lay.get("pipe") else None, "unlabelled": sum(1 for p in self.st["profiles"] if p["id"] not in self.labels)}

    def render(self, n: int = 4, tag: str = "render") -> tuple[str, list]:
        lay = self.layout()
        names = self.st["model"]["names"]
        idx = np.linspace(0, len(names) - 1, min(n, len(names))).round().astype(int)
        d = self.attempt_dir / f"{tag}{self.decision_rev}"; d.mkdir(parents=True, exist_ok=True)
        images = []
        for i in idx:
            img = self._photo(int(i))
            if img is None:
                continue
            self._draw_layout(img, lay, int(i))
            small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            path = d / f"{Path(names[i]).stem}.jpg"
            cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
            images.append((f"photograph {Path(names[i]).stem} ({i + 1} of {len(names)} along the walk) with the layout drawn: posts white, anchors yellow, trees green, wires cyan, pipe magenta", path))
        images += self._cloud_views(lay, f"{tag}{self.decision_rev}")
        summary = self._summary(lay)
        self.last_render = {"summary": summary, "sheets": [str(p) for _, p in images[:len(idx)]], "rev": self.decision_rev}
        self.checked_rev = self.decision_rev
        fr = self.st["frame"]
        text = (f"Capture {self.capture}: {len(names)} frames, {len(self.st['P'])} cloud points. Known post height {self.hyp['post_height_m']} m"
                + (f"; a scale of {self.hyp['scale_m_per_unit']} m/unit is given for this input" if self.hyp.get("scale_m_per_unit") else "")
                + f". Camera {fr['camera_height_units'] * self.s:.2f} m high at the current scale.\nLayout: {json.dumps(summary)}\n"
                + "Trees are drawn with their traced branches once trace_trees ran (a plain trunk line before, or where no skeleton could be traced).\n"
                + "Objects: " + ", ".join(f"[{o['id']}] {o['category']} x {o['x_m']:.1f}" for o in self._objects(lay)))
        return text, images

    def objects(self, tag: str = "objects") -> tuple[str, list]:
        lay = self.layout()
        objs = self._objects(lay)
        lines = [f"{len(objs)} objects (x along the row in metres):"]
        crops = []
        for o in objs:
            cat = o["category"]
            if cat == "post":
                desc = f"top {o['top_m']:.2f} m, radius {o['radius_m']:.3f}, tilt {o['tilt_deg']:.0f} deg, {o['source']}; saturation {self._profile(o['id'])['saturation']:.2f}"
            elif cat == "anchor":
                desc = f"length {o['length_m']:.2f} m, radius {o['radius_m']:.3f}, tilt {o['tilt_deg']:.0f} deg"
            elif cat == "tree":
                desc = f"height {o['height_m']:.2f} m, lean {o['lean_deg']:.0f} deg, canopy radius {o['canopy_radius_m']:.2f}, {o['branch_count']} branches; saturation {self._profile(o['id'])['saturation']:.2f}"
            elif "kind_hint" in o:
                desc = f"grey segment, length {o['length_m']:.2f} m, radius {o['radius_m']:.3f}, tilt {o['tilt_deg']:.0f} deg, {o['n_points']} points; looks like a {o['kind_hint']}"
            else:
                desc = f"column top {o['top_m']:.2f} m, radius {o['radius_m']:.3f}, saturation {o['saturation']:.2f}, {o['n_points']} points"
            near = [q["id"] for q in objs if q["id"] != o["id"] and q["category"] in ("post", "tree") and abs(q["x_m"] - o["x_m"]) < 0.6]
            lines.append(f"  [{o['id']}] {cat:6s} x {o['x_m']:6.2f}  {desc}" + (f"  (within 0.6 m of {near})" if near else ""))
            axis = self._axis_m(o) if ("top" in o or cat == "tree") else self._column_axis_m(self._profile(o["id"]))
            x_u = axis[0, 0] / self.s
            i = self._nearest_cam(x_u)
            u, v, z = self.project(self._to_u(axis), i)
            if not (z > 0.2).all():
                i = self._nearest_cam(x_u, offset_u=-1.0 / self.s)
                u, v, z = self.project(self._to_u(axis), i)
            img = self._photo(i)
            if img is None or not (z > 0.2).all():
                continue
            H, W = img.shape[:2]
            x0, x1 = int(np.clip(u.min() - 0.12 * W, 0, W - 1)), int(np.clip(u.max() + 0.12 * W, 1, W))
            y0, y1 = int(np.clip(v.min() - 0.05 * H, 0, H - 1)), int(np.clip(v.max() + 0.05 * H, 1, H))
            if x1 - x0 < 20 or y1 - y0 < 40:
                continue
            crop = img[y0:y1, x0:x1].copy()
            col = COLOUR.get(cat, (160, 160, 160))
            for k in range(len(u) - 1):
                cv2.line(crop, (int(u[k] - x0), int(v[k] - y0)), (int(u[k + 1] - x0), int(v[k + 1] - y0)), col, 1)
            f = CROP_H / crop.shape[0]
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            cv2.putText(crop, f"[{o['id']}] {cat}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            crops.append(crop)
        images = []
        d = self.attempt_dir / "objects"; d.mkdir(parents=True, exist_ok=True)
        for k in range(0, len(crops), CROPS_PER_SHEET):
            row = crops[k:k + CROPS_PER_SHEET]
            sheet = np.concatenate([np.concatenate([c, np.full((CROP_H, 4, 3), 255, np.uint8)], axis=1) for c in row], axis=1)
            path = d / f"{tag}_{k // CROPS_PER_SHEET}.jpg"
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
            images.append((f"objects {k}-{k + len(row) - 1}: photo crops with the object's axis drawn in its category colour", path))
        return "\n".join(lines), images

    # ------------------------------------------------------------------ decisions
    def set_category(self, categories: dict) -> str:
        col_ids = {p["id"] for p in self.st["profiles"]}
        seg_ids = {q["id"] for q in self.st.get("segments_u", [])}
        bad, posts_changed = [], False
        for k, v in categories.items():
            oid = int(k)
            if v not in LABELS or (oid not in col_ids and oid not in seg_ids):
                bad.append(k); continue
            if oid in seg_ids and v not in ("anchor", "other"):
                bad.append(f"{k} (a grey segment can only be anchor or other)"); continue
            if oid in col_ids and v == "anchor":
                bad.append(f"{k} (a column cannot be an anchor; anchors are grey segments, ids 1000 and up)"); continue
            posts_changed |= (self.labels.get(oid) == "post") != (v == "post")
            self.labels[oid] = v
        note = self._changed(posts_changed)
        counts = {lab: sum(1 for v in self.labels.values() if v == lab) for lab in LABELS}
        unl = sum(1 for p in self.st["profiles"] if p["id"] not in self.labels)
        return f"categories now: {counts}; {unl} columns unlabelled{note}" + (f"; ignored {bad}" if bad else "")

    def add(self, category: str, x_m: float, tag: str = "added") -> tuple[str, list]:
        s = self.s
        x_u = self.lo.snap_column(self.st["P"], x_m / s, self.st["y_row_u"], s, hyp=self.hyp)
        near = [q for q in self.st["profiles"] if abs(q["x_u"] - x_u) * s < 0.15]
        if near:
            q = near[0]
            posts_changed = (self.labels.get(q["id"]) == "post") != (category == "post")
            self.labels[q["id"]] = category
            return f"object [{q['id']}] already stands at x {q['x_u'] * s:.2f}; now {category}{self._changed(posts_changed)}", []
        pr = self.lo.column_profile(self.st["P"], self.st["C"], x_u, self.st["y_row_u"], s)
        if pr is None:
            return f"no points stack at x = {x_m:.2f} m (within 0.3 m of the row line)", []
        pr["branchiness"] = 0.0
        pr["id"] = max([p["id"] for p in self.st["profiles"]] + [-1]) + 1
        self.st["profiles"].append(pr)
        self.labels[pr["id"]] = category
        note = self._changed(category == "post")
        return (f"object [{pr['id']}] added as {category} at x {pr['x_u'] * s:.2f} (snapped to the stack near {x_m:.2f}): top {pr['top_contig_m']:.2f}, "
                f"radius {pr['radius_med_m']:.3f}, saturation {pr['saturation']:.2f}, {pr['n_core']} points{note}"), self._crop(pr, tag)

    def move(self, oid: int, x_m: float, tag: str = "moved") -> tuple[str, list]:
        p = self._profile(int(oid))
        if p is None:
            return f"no column with id {oid} (anchors cannot be moved; set them to other and add a post if needed)", []
        s = self.s
        x_u = self.lo.snap_column(self.st["P"], x_m / s, self.st["y_row_u"], s, hyp=self.hyp)
        pr = self.lo.column_profile(self.st["P"], self.st["C"], x_u, self.st["y_row_u"], s)
        if pr is None:
            return f"no points stack at x = {x_m:.2f} m", []
        pr["id"], pr["branchiness"] = p["id"], p.get("branchiness", 0.0)
        self.st["profiles"][self.st["profiles"].index(p)] = pr
        note = self._changed(self.labels.get(p["id"]) == "post")
        return f"object [{p['id']}] moved to x {pr['x_u'] * s:.2f}: top {pr['top_contig_m']:.2f}, radius {pr['radius_med_m']:.3f}{note}", self._crop(pr, tag)

    def _crop(self, pr: dict, tag: str) -> list:
        i = self._nearest_cam(pr["x_u"])
        u, v, z = self.project(self._to_u(self._column_axis_m(pr)), i)
        img = self._photo(i)
        if img is None or not (z > 0.2).all():
            return []
        H, W = img.shape[:2]
        x0, x1 = int(np.clip(u.min() - 0.12 * W, 0, W - 1)), int(np.clip(u.max() + 0.12 * W, 1, W))
        y0, y1 = int(np.clip(v.min() - 0.05 * H, 0, H - 1)), int(np.clip(v.max() + 0.05 * H, 1, H))
        crop = img[y0:y1, x0:x1].copy()
        for k in range(len(u) - 1):
            cv2.line(crop, (int(u[k] - x0), int(v[k] - y0)), (int(u[k + 1] - x0), int(v[k + 1] - y0)), (0, 255, 255), 1)
        path = self.attempt_dir / f"{tag}_{pr['id']}.jpg"
        cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return [(f"object [{pr['id']}] with its measured axis", path)]

    def set_scale(self, source: str, metres_per_unit: float | None = None) -> str:
        if source == "value":
            if not metres_per_unit:
                return "source=value needs metres_per_unit"
            scale, src = float(metres_per_unit), "given by the agent"
        else:
            if not self._posts():
                return "no object is a post: set_category first, or use source=value"
            try:
                scale, src = self.lo.scale_from_posts(self.st, self._posts(), self.s, self.hyp)
            except ValueError as exc:       # no scale from these posts: the agent is told, and the scale stays
                return f"{exc}; the scale stays {self.s:.4f} m/unit ({self.dec['scale_source']}). Check which objects are posts, or set_scale with source=value"
        note = self._set_scale(scale, src)
        self.scale_set = True
        self.decision_rev += 1
        tops = [round(p.get("post_top_m", p["top_contig_m"]), 2) for p in self._posts()]
        return f"post tops now {tops} m against the known {self.hyp['post_height_m']} m{note}"

    def wires_tool(self, tag: str = "wires") -> tuple[str, list]:
        centres, counts = self.lo.wire_histogram(self.st["P"], self._trunks_u(), self._posts(), self.st["y_row_u"], self.s, self.hyp)
        cand = self.lo.detect_wires(self.st["P"], self._trunks_u(), self._posts(), self.st["y_row_u"], self.s, self.hyp)
        H, W = 300, 900
        img = np.full((H, W, 3), 255, np.uint8)
        if counts.max() > 0:
            for c, n in zip(centres, counts):
                x = int((c - centres[0]) / (centres[-1] - centres[0]) * (W - 40)) + 20
                cv2.line(img, (x, H - 20), (x, H - 20 - int(240 * n / counts.max())), (60, 60, 60), 2)
        for w in cand:
            x = int((w["z_m"] - centres[0]) / (centres[-1] - centres[0]) * (W - 40)) + 20
            cv2.putText(img, f"{w['z_m']:.2f}", (x - 18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.putText(img, f"height histogram of row-line points between trees and posts, {centres[0]:.1f} to {centres[-1]:.1f} m (left to right)", (6, H - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        path = self.attempt_dir / f"{tag}.png"
        cv2.imwrite(str(path), img)
        self._wire_candidates = cand
        return (f"candidate wire heights (m, by peak strength): {[(round(w['z_m'], 2), int(w['count'])) for w in sorted(cand, key=lambda w: -w['count'])]}; "
                f"current wires {[round(w['z_m'], 2) for w in self.dec['wires']]}; the posts are {self.hyp['post_height_m']} m tall"), [("wire height histogram; red = candidate heights", path)]

    def set_wires(self, heights_m: list) -> str:
        cand = {round(w["z_m"], 2): w for w in getattr(self, "_wire_candidates", [])}
        top = self.hyp["post_height_m"]
        if any(h > top for h in heights_m):
            return f"no wire can hang above the post tops ({top} m): {[h for h in heights_m if h > top]}"
        wires = []
        for hgt in heights_m:
            near = min(cand.values(), key=lambda w: abs(w["z_m"] - hgt)) if cand else None
            if near and abs(near["z_m"] - hgt) < 0.1:
                wires.append(near)
            else:                               # seen in the images, no peak in the cloud
                wires.append({"z_m": float(hgt), "count": 0.0})
        self.dec["wires"] = sorted(wires, key=lambda w: w["z_m"])
        self.dec["wires_set"] = True
        self.decision_rev += 1
        return f"wires: {[round(w['z_m'], 2) for w in self.dec['wires']]} m"

    def pipe_tool(self, tag: str = "pipe") -> tuple[str, list]:
        lay = self.layout()
        Pm = self.lo.metric_points(self.st, self.s)
        cand = self.lo.pipe_candidate(Pm, [t["x_m"] for t in lay["trees"]])
        sel = (np.abs(Pm[:, 1]) < 0.25) & (Pm[:, 2] > 0.0) & (Pm[:, 2] < 1.0)
        H, W = 300, 1200
        img = np.full((H, W, 3), 255, np.uint8)
        x0, x1 = Pm[:, 0].min(), Pm[:, 0].max()
        i = ((Pm[sel, 0] - x0) / (x1 - x0) * (W - 1)).astype(int); j = (H - 1 - Pm[sel, 2] / 1.0 * (H - 1)).astype(int)
        img[j, i] = (90, 90, 90)
        if cand:
            r = int(H - 1 - cand["z_m"] * (H - 1)); cv2.line(img, (0, r), (W - 1, r), (255, 0, 255), 1)
        cv2.putText(img, f"side view of the row line band (|y| < 0.25 m), 0 to 1 m up, x {x0:.0f} to {x1:.0f} m; magenta = the candidate line", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        path = self.attempt_dir / f"{tag}.png"
        cv2.imwrite(str(path), img)
        text = (f"candidate irrigation line at {cand['z_m']:.2f} m: {cand['n_points']} points over {cand['x_span_m']:.1f} m of the row" if cand
                else "no dense horizontal line of points between 0.2 and 0.65 m on the row line")
        return text + f"; current pipe: {self.dec.get('pipe')}", [("the row line band from the side", path)]

    def set_pipe(self, z_m) -> str:
        self.dec["pipe"] = {"z_m": float(z_m)} if z_m is not None else None
        self.decision_rev += 1
        return f"pipe: {self.dec['pipe']}"

    def trace_trees(self) -> str:
        if not self.scale_set:
            return "set_scale first: the trees are traced in metres"
        if not self._trunks_u():
            return "no column is labelled tree"
        t0 = time.time()
        self._tree_cache = {}
        self.trees_meta = treebuild.build(self.capture, self.st, self.dec, self.layout(), self.cams)
        self.trees_rev = self.decision_rev
        self._trees_key_traced = self._trees_key()
        n_ok = sum(1 for v in self.trees_meta.values() if v)
        failed = sorted(k for k, v in self.trees_meta.items() if not v)
        return (f"{n_ok} trees traced in {time.time() - t0:.0f} s" + (f"; no skeleton for {failed} (too few points)" if failed else "")
                + "; render to see the traced branches, trees to review each one")

    def _request(self, oid: int) -> dict | None:
        info = self.trees_meta.get(oid)
        if not info:
            return None
        req = dict(info["generator"])
        req.update({k: v for k, v in self.requests.get(oid, {}).items()})
        return req

    def trees_tool(self, ids: list | None = None, tag: str = "trees") -> tuple[str, list]:
        if self.trees_rev < 0:
            return "trace_trees first", []
        lay = self.layout()
        trees = [t for t in lay["trees"] if ids is None or t["id"] in ids]
        lines = [f"{len(trees)} trees (x along the row; the request is what the L-TreeSim generator would grow the tree from):"]
        crops = []
        for t in trees:
            info = self.trees_meta.get(t["id"])
            if not info:
                lines.append(f"  [{t['id']}] x {t['x_m']:6.2f}: no skeleton traced ({t['n_points']} points)")
                continue
            sk, co = info["skeleton"], info["completion"]
            req = self._request(t["id"])
            lines.append(f"  [{t['id']}] x {t['x_m']:6.2f}: trunk traced to {sk['traced_top_m']:.2f} m ({sk.get('n_trunk_joined', 0)} pieces continue it), {info['top_m']:.2f} m with the "
                         f"generated leader (+{co.get('leader_added_m', 0.0):.2f} m, at most 0.30 m), the cloud's top in its cell {t['height_m']:.2f} m; {info['num_branches']} branches "
                         f"({sk['n_pieces']} pieces: {sk['n_attached']} bridged in the photographs, {co.get('bridged', 0)} bridged on completion, {sk['n_dropped'] + co.get('dropped', 0)} dropped: {sk['n_dropped']} not on wood in the photographs, {co.get('dropped', 0)} with no junction on the tree, {co.get('dropped_m', 0.0):.2f} m); "
                         f"request {json.dumps(req)}")
            tree = self._tree(t["id"])
            foot = np.array([t["x_m"], t["y_m"], 0.0])
            x_u = t["x_m"] / self.s
            i = self._nearest_cam(x_u)
            img = self._photo(i)
            if img is None:
                continue
            H, W = img.shape[:2]
            us, vs = [], []
            for k in tree.woody():
                u, v, z = self.project(self._to_u(tree.pts(k) + foot), i)
                if (z > 0.3).all():
                    us.append(u); vs.append(v)
            if not us:
                continue
            u_all, v_all = np.concatenate(us), np.concatenate(vs)
            x0, x1 = int(np.clip(u_all.min() - 0.05 * W, 0, W - 1)), int(np.clip(u_all.max() + 0.05 * W, 1, W))
            y0, y1 = int(np.clip(v_all.min() - 0.03 * H, 0, H - 1)), int(np.clip(v_all.max() + 0.03 * H, 1, H))
            if x1 - x0 < 20 or y1 - y0 < 40:
                continue
            crop = img[y0:y1, x0:x1].copy()
            for k, (u, v) in enumerate(zip(us, vs)):
                cv2.polylines(crop, [np.c_[u - x0, v - y0].astype(np.int32)], False, COLOUR["tree"], 2 if k == 0 else 1)
            f = CROP_H / crop.shape[0]
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
            cv2.putText(crop, f"[{t['id']}]", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            crops.append(crop)
        images = []
        d = self.attempt_dir / "trees"; d.mkdir(parents=True, exist_ok=True)
        per = 6
        for k in range(0, len(crops), per):
            row = crops[k:k + per]
            sheet = np.concatenate([np.concatenate([c, np.full((CROP_H, 4, 3), 255, np.uint8)], axis=1) for c in row], axis=1)
            path = d / f"{tag}_{k // per}.jpg"
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
            images.append((f"initial simulated trees {k}-{k + len(row) - 1}: photo crops with the traced skeleton in green", path))
        return "\n".join(lines), images

    def set_tree(self, inp: dict) -> str:
        oid = int(inp["id"])
        if oid not in self.trees_meta:
            return f"no initial simulated tree with id {oid}"
        req = self.requests.setdefault(oid, {})
        for k in ("mature_height_m", "branches_per_tree", "child_levels", "branch_length_scale", "note", "traced"):
            if k in inp and inp[k] is not None:
                req[k] = inp[k]
        self.decision_rev += 1
        return f"tree [{oid}]: {json.dumps(self._request(oid))}"

    def finalize(self) -> dict:
        """The trees rebuilt where the decisions changed their cells (everything when the scale moved), the requests
        written, then the layout."""
        if abs(self.s / self.scale0 - 1.0) > treebuild.SCALE_TOL:
            self.cams = treebuild.views(self.capture, self.st, self.dec, force=True)
            self.scale0 = self.s
        self.trees_meta = treebuild.build(self.capture, self.st, self.dec, self.layout(), self.cams)
        info = {}
        for k, v in self.trees_meta.items():
            if not v:
                continue
            req = self._request(k)
            v = dict(v, generator=req, traced=self.requests.get(k, {}).get("traced", True) is not False)
            Path(v["tree_dir"], "request.json").write_text(json.dumps({"tree": {kk: req[kk] for kk in ("mature_height_m", "branches_per_tree", "child_levels") if kk in req},
                                                                       "branch_length_m": req.get("branch_length_m"), "branch_length_scale": req.get("branch_length_scale"),
                                                                       "trunk_radius_m": req.get("trunk_radius_m"), "note": req.get("note"), "initial_tree": v["tree"] if v["traced"] else None}, indent=1))
            info[k] = v
        out = self.lo.finalize(self.st, self.dec, self.hyp, info)
        treebuild.final_cameras(self.capture)
        return out

    # ------------------------------------------------------------------ sessions
    def run_generator(self, attempt: int, feedback: dict | None) -> dict:
        self.attempt_dir = self.out / f"attempt_{attempt}"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        sess = vlm.Session(SYSTEM, TOOLS, self.attempt_dir / "generator.jsonl", model=self.model_name)
        sess.add_text(f"Capture {self.capture}. Budget: {MAX_ROUNDS} rounds. Start with render.")
        if feedback:
            sess.add_text("Verifier feedback from the previous attempt; treat its pending checklist as your todo list:\n"
                          + json.dumps({k: feedback.get(k) for k in ("visual_difference", "approval_checklist", "suggested_fixes") if feedback.get(k)}, indent=1))
            for pi in feedback.get("problem_images", [])[:3]:
                if pi.get("path") and Path(pi["path"]).exists():
                    sess.add_image(pi["path"], f"Problem image from the verifier: {pi.get('note', '')}")
        ended, summary = False, ""
        for rnd in range(MAX_ROUNDS + 1):
            last = rnd == MAX_ROUNDS
            sess.add_text(f"[Round {rnd + 1}/{MAX_ROUNDS}{'; this is the last round: call end with your summary' if last else ''}]")
            text, calls = sess.step()
            if last and not any(c["name"] == "end" for c in calls):
                summary = text
                break
            if not calls:
                sess.add_text("Use the tools: render, objects, set_category, add, move, set_scale, wires, set_wires, pipe, set_pipe, trace_trees, trees, set_tree, end.")
                continue
            for call in calls:
                if ended:
                    sess.add_tool_result(call["id"], "session already ended", is_error=True)
                    continue
                name, inp = call["name"], call["input"] or {}
                try:
                    if name == "render":
                        t, im = self.render(int(inp.get("n", 4)), tag=f"r{rnd + 1}_render")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "objects":
                        t, im = self.objects(tag=f"r{rnd + 1}")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_category":
                        sess.add_tool_result(call["id"], self.set_category(inp.get("categories", {})))
                    elif name == "add":
                        t, im = self.add(inp.get("category", "tree"), float(inp["x_m"]), tag=f"r{rnd + 1}_added")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "move":
                        t, im = self.move(int(inp["id"]), float(inp["x_m"]), tag=f"r{rnd + 1}_moved")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_scale":
                        sess.add_tool_result(call["id"], self.set_scale(inp.get("source", "posts"), inp.get("metres_per_unit")))
                    elif name == "wires":
                        t, im = self.wires_tool(tag=f"r{rnd + 1}_wires")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_wires":
                        sess.add_tool_result(call["id"], self.set_wires([float(h) for h in inp.get("heights_m", [])]))
                    elif name == "pipe":
                        t, im = self.pipe_tool(tag=f"r{rnd + 1}_pipe")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_pipe":
                        sess.add_tool_result(call["id"], self.set_pipe(inp.get("z_m")))
                    elif name == "trace_trees":
                        sess.add_tool_result(call["id"], self.trace_trees())
                    elif name == "trees":
                        t, im = self.trees_tool(inp.get("ids"), tag=f"r{rnd + 1}")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_tree":
                        sess.add_tool_result(call["id"], self.set_tree(inp))
                    elif name == "end":
                        why = ("set_scale first" if not self.scale_set else "trace_trees on the current decisions first" if self.trees_rev < 0 or self._layout_changed_since_trees()
                               else "render the current decisions first" if self.checked_rev != self.decision_rev else "")
                        if why and not last:
                            sess.add_tool_result(call["id"], f"end refused: {why}.", is_error=True)
                        else:
                            ended, summary = True, inp.get("summary", "")
                            sess.add_tool_result(call["id"], "ended")
                    else:
                        sess.add_tool_result(call["id"], f"unknown tool {name}", is_error=True)
                except Exception as exc:  # noqa: BLE001 - the model must see the failure and go on
                    log.exception("tool %s failed", name)
                    sess.add_tool_result(call["id"], f"tool {name} failed: {exc}", is_error=True)
            if ended:
                break
        log.info("%s foreground attempt %d: generator %s after %d rounds; usage %s", self.capture, attempt, "ended" if ended else "cut off", len(sess.rounds), sess.usage)
        return {"ended": ended, "rounds": len(sess.rounds), "summary": summary, "usage": sess.usage, "decisions": json.loads(json.dumps(self.dec)), "requests": json.loads(json.dumps(self.requests)), "render": self.last_render}

    def _layout_changed_since_trees(self) -> bool:
        """Whether a tree or post decision came after the last trace_trees (wires, pipe and requests do not need one)."""
        return self._trees_key() != getattr(self, "_trees_key_traced", None)

    def _trees_key(self) -> tuple:
        return (round(self.s, 5), tuple(sorted((p["id"], round(p["x_u"], 4)) for p in self.st["profiles"] if self.labels.get(p["id"]) in ("tree", "post"))),
                tuple(sorted(k for k, v in self.labels.items() if v == "anchor")))

    def verify(self, attempt: int, gen: dict) -> dict:
        vdir = self.out / f"attempt_{attempt}"
        system = ("You verify the layout an agent decided for an orchard row, drawn into the photographs: trellis posts (white, base to top), "
                  "anchors (yellow, leaning), the trees' traced branches (green skeletons), wires (cyan) and the irrigation line (magenta). "
                  "Reject only for clear errors the system can act on: a white line on a bark trunk with branches, a green line on a straight pole; a visible post or trunk without "
                  "a drawing; two skeletons on one trunk; skeletons standing beside the trunks (a wrong scale or row line); a skeleton that is clearly not the tree under it; wires at heights where the photos show none or missing where "
                  "they clearly run; post tops far from the stated post height; a camera height that is not plausible for a hand-held or rig camera. Respond with ONLY a JSON object:\n"
                  '{"visual_difference": str, "approved": bool, "edit_suggestion": str, "approval_checklist": [{"id": str, "requirement": str, '
                  '"status": "pending"|"done", "evidence": str}], "problem_images": [{"path": str, "note": str}], '
                  '"suggested_fixes": [{"issue_id": str, "fix_summary": str, "implementation_hint": str, "priority": "high"|"medium"|"low"}], '
                  '"regression_check": str}. Keep it under 600 words.')
        sess = vlm.Session(system, [], vdir / "verifier.jsonl", model=self.model_name, max_tokens=8000)
        ren = gen.get("render") or {}
        sess.add_text(f"Capture {self.capture}, attempt {attempt}. Layout: {json.dumps(ren.get('summary'))}.\n"
                      f"Generator's summary: {gen.get('summary', '')}\nSheets follow.")
        for p in ren.get("sheets", []):
            sess.add_image(p, Path(p).name)
        text, _ = sess.step()
        try:
            verdict = vlm.json_block(text, keys=("approved", "visual_difference"))
        except ValueError:
            verdict = {"approved": False, "visual_difference": text[:500], "approval_checklist": [], "problem_images": [], "suggested_fixes": []}
        for pi in verdict.get("problem_images", []):
            name = Path(str(pi.get("path", ""))).name
            match = [p for p in ren.get("sheets", []) if Path(p).name == name]
            pi["path"] = match[0] if match else None
        verdict["usage"] = sess.usage
        (vdir / "verdict.json").write_text(json.dumps(verdict, indent=1))
        return verdict


def run(capture: str, attempts: int = ATTEMPTS, model: str = vlm.DEFAULT_MODEL, force: bool = False) -> dict:
    agent = ForegroundAgent(capture, model=model, force=force)
    feedback, history = None, []
    best = None
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        gen = agent.run_generator(attempt, feedback)
        if agent.checked_rev != agent.decision_rev or agent.last_render is None:
            agent.render()
            gen["render"] = agent.last_render
        verdict = agent.verify(attempt, gen)
        state = {"dec": json.loads(json.dumps(agent.dec)), "profiles": [dict(p) for p in agent.st["profiles"]], "hyp": dict(agent.hyp),
                 "requests": json.loads(json.dumps(agent.requests)), "scale_set": agent.scale_set}
        entry = {"attempt": attempt, "approved": bool(verdict.get("approved")), "summary": gen["summary"], "layout": gen["render"]["summary"] if gen.get("render") else None,
                 "rounds": gen["rounds"], "usage": gen["usage"], "seconds": round(time.time() - t0)}
        history.append(entry)
        log.info("%s foreground attempt %d: %s, verifier %s (%d s)", capture, attempt, json.dumps(entry["layout"]), "approved" if entry["approved"] else "rejected", entry["seconds"])
        n_pending = sum(1 for c in verdict.get("approval_checklist", []) if c.get("status") != "done")
        if best is None or entry["approved"] or n_pending < best[0]:
            best = (0 if entry["approved"] else n_pending, attempt, state)
        if entry["approved"]:
            break
        feedback = verdict
    _, best_attempt, state = best
    agent.dec, agent.st["profiles"], agent.hyp, agent.scale_set = state["dec"], state["profiles"], state["hyp"], state["scale_set"]
    agent.dec["labels"] = {int(k): v for k, v in agent.dec["labels"].items()}
    agent.requests = {int(k): v for k, v in state["requests"].items()}
    out = agent.finalize()
    shutil.copy(config.recon_dir(capture) / "fused" / "layout.json", agent.out / "layout.json")
    (agent.out / "agent.json").write_text(json.dumps({"capture": capture, "model": model, "attempts": history, "best_attempt": best_attempt}, indent=1))
    return out
