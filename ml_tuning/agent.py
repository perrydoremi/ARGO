"""The materials-and-lighting agent: the ``tune`` stage.

The bark and ground materials are first extracted with Material Palette (``ml_tuning.material``). The generator then
renders the final scene beside the frames and adjusts the lighting and the materials with its tools. ``fit_gains``
also fits the gains and the sun strength by rendering. A verifier judges the final sheets. An approved attempt is
kept, else the one with the lowest background error.

Tools: render, fit_gains, set_gains, set_light, set_material, end. Builds the final scene ``scenes/t0_default/`` (the
refined dormant trees on the default background) and writes the appearance into ``background/default.json`` and
``appearance.json``. Outputs: ``outputs/<row>/agents/tune/``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from reasoning.background import measure as bg

from argo import compare, config, evaluate, layers, render as render_mod, scene

from reconstruction import recon
from argo import vlm

log = logging.getLogger("argo.agent.tune")

ATTEMPTS = 2    #: generator / verifier attempts
MAX_ROUNDS = vlm.MAX_ROUNDS
FRAMES = 6    #: frames rendered beside their photographs per render call

TOOLS = [
    {"name": "render", "description": "Compose the scene with the current appearance and render n frames from the filmed cameras (about a minute): photo | render sheets, and per region (sky, ground) the photo's and the render's mean colour and the errors (sky and ground colour error in 8-bit levels, horizon offset in px; lower is better). Use it first, and after every change.",
     "input_schema": {"type": "object", "properties": {"n": {"type": "integer", "default": FRAMES, "minimum": 2, "maximum": 10}}}},
    {"name": "fit_gains", "description": "Fit the sky gain, the ground gain and the sun strength to the photographs by rendering 8 frames per step (about 30 s a step); the fitted values replace the current ones.",
     "input_schema": {"type": "object", "properties": {"steps": {"type": "integer", "default": 3, "minimum": 1, "maximum": 5}}}},
    {"name": "set_gains", "description": "Multipliers on the sky map and the ground materials, each a number or an [r, g, b] triple, 0.05 to 20: sky (the sky map's brightness and tint), ground (every layer's albedo). Only the ones given change. (fit_gains keeps within 0.25 to 4; set what it cannot reach yourself.)",
     "input_schema": {"type": "object", "properties": {"sky": {}, "ground": {}}}},
    {"name": "set_light", "description": "The lighting: dome_intensity (the sky light's strength), sun_intensity (0 for no sun), sun_azimuth_deg and sun_elevation_deg (the sun's direction; azimuth from +x along the row towards +y across it), sun_angle_deg (the sun's angular size: 0.53 is the real sun with crisp shadow edges; 2 to 6 softens the edges as haze does). Only the ones given change.",
     "input_schema": {"type": "object", "properties": {"dome_intensity": {"type": "number"}, "sun_intensity": {"type": "number"}, "sun_azimuth_deg": {"type": "number"}, "sun_elevation_deg": {"type": "number"}, "sun_angle_deg": {"type": "number"}}}},
    {"name": "set_material", "description": "The reflectance of one surface: bark (every trunk and branch: its material was extracted from the photographed trunks; gain multiplies its albedo, a number or [r, g, b], 0.05 to 20), posts (the trellis posts and anchors: color [r, g, b] in 0-1 linear albedo, times a gain like the bark's, which it shares until its own is set), or a ground layer the background agent declared, by its name (gain multiplies its albedo on top of the ground gain: the one surface whose hue or brightness is off, the others untouched); roughness 0-1 (0 mirror, 1 matte) and specular 0-1 for every surface: on the bark and posts the reflectance at normal incidence (0.05 matte wood, 0.2 wet or glossy), on a ground layer the share of the surface that reflects the sky (0 matte soil or grass, 0.1-0.3 snow, ice or wet soil).",
     "input_schema": {"type": "object", "properties": {"surface": {"type": "string"}, "color": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                                                       "gain": {"type": ["number", "array"], "items": {"type": "number"}}, "roughness": {"type": "number"}, "specular": {"type": "number"}}, "required": ["surface"]}},
    {"name": "end", "description": "Finish with the current appearance. Refused until render ran after the last change.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]

SYSTEM = """You tune the appearance of a 3D orchard scene rebuilt from photographs walked along a row: the ground layers' extracted materials, the sky map, the sun, the bark, so that renders from the filmed cameras look like the photographs. The geometry is fixed; you change gains, lights and materials only.

Read each photo | render sheet and the numbers: is the render darker or brighter than the photo as a whole (dome and sun strength, all gains together)? Is the sky's colour or brightness off (sky gain)? The ground (ground gain, every layer)? Are there shadows in the render where the photo has none (sun off), none where the photo has crisp ones (sun on, its direction from the shadows), too hard or too soft? An overcast capture (the background agent found no sun) gets no sun at all. Is the wood too dark, too light, too red or too grey (bark gain)? Is one ground layer off in hue or brightness while the others fit (that layer's gain)? Do the posts look like the photographed ones (post colour and gain)? Does the ground reflect the sky where the photo's does (snow, ice, wet soil: lower roughness, higher specular) or lie matte? Does wet bark glint in the photo but not the render (bark specular)? The region errors tell you how far off the colours are; the sheets tell you why.

Workflow: render; fit_gains when the render is uniformly off and the lighting is right (it fits the gains and the sun strength numerically); set_gains, set_light, set_material for what the fit cannot judge; render again; end when the sheets match and the errors stopped falling, with a summary of what you changed and why."""


class TuneAgent:
    def __init__(self, row: str, scene_name: str = config.FINAL_SCENE, out_dir: Path | None = None, model: str = vlm.DEFAULT_MODEL, force: bool = False):
        self.row, self.scene, self.model = row, scene_name, model
        self.fg = bg.load_appearance(row)
        trees, background, articulated, refine_tag = scene.parse_name(scene_name)
        why = self._rebuild_reason(row, scene_name, force)
        if why:
            log.info("%s: building scene %s (%s)", row, scene_name, why)
            p = config.scene_dir(row, scene_name) / "layout.json"
            opts = json.loads(p.read_text()).get("build", {}) if p.exists() and not force else {}    # a rebuilt scene keeps how it was built
            opts.update(trees=trees, background=background, articulated=articulated, refine_tag=refine_tag)
            if articulated:                # the physics assets of the trees the scene references
                from refinement import refine
                from argo import treefit
                treefit.ensure_articulated(row)
                refine.ensure_articulated(row, refine_tag)
            scene.build_layout(row, **opts)
        else:                                   # an existing scene keeps its geometry: only its appearance is tuned
            log.info("%s: tuning the existing scene %s (its geometry is kept)", row, scene_name)
        self.bg_name = background
        self.rec = bg.load(row, self.bg_name) if background != config.PLAIN else None
        if self.rec is None:
            raise RuntimeError(f"{row}: scene {scene_name} stands on no background record ({background}); build it on one (scene --background default)")
        if self.rec.get("mode") == "generative":      # the photographs show none of it: nothing to tune against
            raise RuntimeError(f"{row}: scene {scene_name} stands on the generated background {background!r}; materials are tuned once, on {config.FINAL_SCENE}, "
                               "and a generated background brings its own light")
        self._save()
        self.cams, self.shift = bg._frames(row, scene_name)
        self.out = out_dir or config.agent_dir(row, "tune")
        self.out.mkdir(parents=True, exist_ok=True)
        self.attempt_dir = self.out
        self.rev, self.rendered_rev = 0, -1
        self.last_render: dict | None = None
        layers.ensure(row, scene_name)

    @staticmethod
    def _rebuild_reason(row: str, scene_name: str, force: bool) -> str | None:
        """Why the scene is built, or None to keep it: forced, missing, or built from the initial tree list and older than
        the refinement, that list or the layout."""
        p = config.scene_dir(row, scene_name) / "layout.json"
        if force:
            return "forced"
        if not p.exists():
            return "no scene yet"
        lay = json.loads(p.read_text())
        if lay.get("source") != "initial":
            return None
        rd = config.row_dir(row)
        sources = [rd / "trees" / "refine.json", rd / "trees" / "initial.json", config.recon_dir(config.fit_capture(row)) / "fused" / "layout.json"]
        sources += list((rd / "trees" / "variants").glob("refined_[0-9][0-9]/tree.usd"))
        newest = max((q.stat().st_mtime for q in sources if q.exists()), default=0.0)
        return "older than the refinement or the layout" if newest > p.stat().st_mtime else None

    # ------------------------------------------------------------------ the appearance
    def _save(self) -> None:
        self.rec["tuned"] = True                    # marks a record that holds this stage's changes (``start_state``)
        bg.record_path(self.row, self.bg_name).write_text(json.dumps(self.rec, indent=1))
        bg.save_appearance(self.row, self.fg)
        bg.attach(self.row, self.scene, self.rec)

    def appearance(self) -> dict:
        app = {k: self.rec.get(k) for k in ("sky_gain", "ground_gain", "dome_intensity", "sun_intensity", "sun", "sun_angle_deg", "materials")}
        app.update({"bark": {k: v for k, v in (self.fg.get("bark") or {}).items() if k != "material"}, "posts": self.fg.get("posts")})
        over = self.rec.get("materials") or {}      # the agent's overrides win over a layer's extracted values
        app["layers"] = [{"name": lay["name"], "kind": lay.get("kind"), **{k: (over.get(lay["name"]) or {}).get(k, lay.get(k)) for k in ("roughness", "specular")},
                          "gain": (over.get(lay["name"]) or {}).get("gain", [1.0, 1.0, 1.0])} for lay in self.rec.get("layers") or []]
        app.pop("materials", None)
        return app

    def set_gains(self, inp: dict) -> str:
        for name in ("sky", "ground"):
            v = inp.get(name)
            if v is None:
                continue
            v = [float(v)] * 3 if isinstance(v, (int, float)) else [float(x) for x in v]
            self.rec[f"{name}_gain"] = [round(float(np.clip(x, 0.05, 20.0)), 4) for x in v]
        self.rev += 1
        return f"gains now sky {self.rec['sky_gain']} ground {self.rec['ground_gain']}"

    def overcast(self) -> bool:
        """The background agent found no sun in the frames (overcast): the tune keeps the sun off."""
        return ((self.rec.get("params") or {}).get("sun") or {}).get("mode") == "none"

    def set_light(self, inp: dict) -> str:
        if inp.get("dome_intensity") is not None:
            self.rec["dome_intensity"] = float(inp["dome_intensity"])
        wants_sun = (inp.get("sun_intensity") or 0) > 0 or inp.get("sun_azimuth_deg") is not None or inp.get("sun_elevation_deg") is not None
        if wants_sun and self.overcast():
            return "the background agent found the frames overcast (no sun, no cast shadows): the sun stays off; brighten with dome_intensity and the gains"
        if inp.get("sun_intensity") is not None:
            self.rec["sun_intensity"] = float(inp["sun_intensity"])
        if inp.get("sun_angle_deg") is not None:
            self.rec["sun_angle_deg"] = float(np.clip(inp["sun_angle_deg"], 0.2, 15.0))
        if inp.get("sun_azimuth_deg") is not None or inp.get("sun_elevation_deg") is not None:
            sun = dict(self.rec.get("sun") or {"azimuth_deg": 180.0, "elevation_deg": 35.0, "source": "agent"})
            if inp.get("sun_azimuth_deg") is not None:
                sun["azimuth_deg"] = float(inp["sun_azimuth_deg"]) % 360.0
            if inp.get("sun_elevation_deg") is not None:
                sun["elevation_deg"] = float(np.clip(inp["sun_elevation_deg"], 1.0, 89.0))
            sun["source"] = "agent"
            self.rec["sun"] = sun
            if not self.rec.get("sun_intensity"):
                self.rec["sun_intensity"] = bg.SUN_INTENSITY
        if self.rec.get("sun_intensity") == 0:
            self.rec["sun"] = None
        self.rev += 1
        return f"light now dome {self.rec.get('dome_intensity')}, sun {self.rec.get('sun_intensity')} at {self.rec.get('sun')}, angle {self.rec.get('sun_angle_deg', 0.53)} deg"

    def set_material(self, inp: dict) -> str:
        surface = inp.get("surface")
        layers = [lay["name"] for lay in self.rec.get("layers") or []]
        if surface not in ("bark", "posts", *layers):
            return f"unknown surface {surface}; the surfaces are bark, posts" + (f" and the ground layers {layers}" if layers else "")
        vals = {}
        if inp.get("color") is not None and surface == "posts":
            vals["color"] = [round(float(np.clip(c, 0.0, 1.0)), 4) for c in inp["color"]]
        if inp.get("gain") is not None:
            g = inp["gain"]
            vals["gain"] = [round(float(np.clip(x, 0.05, 20.0)), 4) for x in (g if isinstance(g, list) else [g, g, g])]
        for k in ("roughness", "specular"):
            if inp.get(k) is not None:
                vals[k] = round(float(np.clip(inp[k], 0.0, 1.0)), 4)
        if not vals:
            return f"{surface}: nothing to change (color applies to posts; gain, roughness and specular to every surface)"
        if surface == "bark":       # the foreground's materials: the appearance record, used by every scene
            cur = self.fg.setdefault("bark", {})
            cur.update(vals)
            cur = {k: v for k, v in cur.items() if k != "material"}
        elif surface == "posts":
            cur = self.fg.setdefault("posts", {})
            cur.update(vals)
        else:
            cur = self.rec.setdefault("materials", {}).setdefault(surface, {})
            cur.update(vals)
        self.rev += 1
        return f"{surface} now {json.dumps(cur)}"

    def fit_gains(self, steps: int = 3) -> str:
        t0 = time.time()
        self._save()
        self.rec = bg.refine(self.row, self.scene, steps=steps, name=self.bg_name)
        self.rev += 1
        h = self.rec["refinement"]["history"]
        rows = [f"  step {x['step']}: sky {np.round(x['sky_gain'], 2).tolist()} ground {np.round(x['ground_gain'], 2).tolist()} "
                f"sun {x.get('sun_intensity')} -> |log photo/render| {{{', '.join(f'{k} {v:.3f}' for k, v in x['error'].items() if v == v)}}}" for x in h]
        return f"gains fitted in {time.time() - t0:.0f} s (kept: sky {self.rec['sky_gain']}, ground {self.rec['ground_gain']}, sun {self.rec['sun_intensity']}):\n" + "\n".join(rows)

    # ------------------------------------------------------------------ render and compare
    def _pick(self, n: int) -> list:
        return [self.cams[int(i)] for i in np.linspace(0, len(self.cams) - 1, min(n, len(self.cams))).round()]

    def render(self, n: int = FRAMES) -> tuple[str, list]:
        t0 = time.time()
        self._save()
        scene.compose(self.row, self.scene)
        pick = self._pick(n)
        names = [c["name"] for c in pick]
        rdir = render_mod.render(self.row, kinds=("frame",), names=names, every=1, scene=self.scene, force=True,
                                 renders_dir=render_mod.agent_renders(self.row, self.scene))
        d = self.attempt_dir / f"render{self.rev}"
        d.mkdir(parents=True, exist_ok=True)
        images, errs, lines = [], [], []
        plane = bg.plane_in(self.rec, self.shift)
        for cam in pick:
            photo = cv2.imread(str(recon.frames_dir(cam["capture"]) / cam["frame"]))
            rgb = cv2.imread(str(rdir / f"{cam['name']}_rgb.png"))
            if photo is None or rgb is None:
                continue
            if photo.shape[:2] != rgb.shape[:2]:
                photo = cv2.resize(photo, (rgb.shape[1], rgb.shape[0]))
            v = bg._view(self.row, cam, self.rec.get("params", {}).get("sky"), plane)
            lab = v[1] if v is not None else layers.load(self.row, cam["name"])
            seg = cv2.imread(str(rdir / f"{cam['name']}_seg.png"), cv2.IMREAD_UNCHANGED)
            meta = json.loads((rdir / f"{cam['name']}_seg.json").read_text()).get("idToLabels")
            _, rowm = evaluate.row_projection(cam)
            m = compare.background_metrics(photo, rgb, lab, seg, meta, rowm)
            errs.append(m)
            means = bg.region_means(self.row, cam, rdir, self.rec.get("params", {}).get("sky"), plane) or {}
            reg = "; ".join(f"{k}: photo {bg.to_srgb8(np.array(v_[0])[None, None]).ravel()[::-1].tolist()} render {bg.to_srgb8(np.array(v_[1])[None, None]).ravel()[::-1].tolist()}"
                            for k, v_ in means.items() if k != "contrast")
            lines.append(f"{cam['frame']}: sky err {m.get('bg_sky_err', float('nan')):.0f}, ground err {m.get('bg_ground_err', float('nan')):.0f}, horizon {m['bg_horizon_px']:.0f} px; {reg}"
                         + (f"; lit/shadow contrast photo {means['contrast'][0]:.2f} render {means['contrast'][1]:.2f}" if "contrast" in means else ""))
            sheet = np.concatenate([photo, rgb], axis=1)
            cv2.putText(sheet, f"{cam['frame']}  sky err {m.get('bg_sky_err', float('nan')):.0f}  ground err {m.get('bg_ground_err', float('nan')):.0f}  horizon {m['bg_horizon_px']:.0f} px",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            path = d / f"{cam['name']}.jpg"
            cv2.imwrite(str(path), cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
            images.append((f"{cam['frame']}: photo | render", path))
        mean = {k: float(np.nanmean([e[k] for e in errs if k in e])) for k in ("bg_sky_err", "bg_ground_err", "bg_horizon_px") if any(k in e for e in errs)}
        score = mean.get("bg_sky_err", 40.0) + mean.get("bg_ground_err", 60.0) + 0.5 * mean.get("bg_horizon_px", 60.0)
        self.last_render = {"n": len(errs), "mean": mean, "score": score, "rev": self.rev, "sheets": [str(p) for _, p in images], "appearance": self.appearance()}
        self.rendered_rev = self.rev
        text = (f"rendered {len(errs)} frames in {time.time() - t0:.0f} s with {json.dumps(self.appearance())}. Mean errors: sky colour {mean.get('bg_sky_err', float('nan')):.1f}, "
                f"ground colour {mean.get('bg_ground_err', float('nan')):.1f} (8-bit levels), horizon offset {mean.get('bg_horizon_px', float('nan')):.1f} px; score {score:.1f} (lower is better). Per frame (mean colours as 8-bit sRGB [r, g, b]):\n" + "\n".join(lines))
        return text, images

    # ------------------------------------------------------------------ sessions
    def run_generator(self, attempt: int, feedback: dict | None) -> dict:
        self.attempt_dir = self.out / f"attempt_{attempt}"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        sess = vlm.Session(SYSTEM, TOOLS, self.attempt_dir / "generator.jsonl", model=self.model)
        sess.add_text(f"Row {self.row}, scene {self.scene}. Current appearance: {json.dumps(self.appearance())}. Budget: {MAX_ROUNDS} rounds. Start with render.")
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
                sess.add_text("Use the tools: render, fit_gains, set_gains, set_light, set_material, end.")
                continue
            for call in calls:
                if ended:
                    sess.add_tool_result(call["id"], "session already ended", is_error=True)
                    continue
                name, inp = call["name"], call["input"] or {}
                try:
                    if name == "render":
                        t, im = self.render(int(inp.get("n", FRAMES)))
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "fit_gains":
                        sess.add_tool_result(call["id"], self.fit_gains(int(inp.get("steps", 3))))
                    elif name == "set_gains":
                        sess.add_tool_result(call["id"], self.set_gains(inp))
                    elif name == "set_light":
                        sess.add_tool_result(call["id"], self.set_light(inp))
                    elif name == "set_material":
                        sess.add_tool_result(call["id"], self.set_material(inp))
                    elif name == "end":
                        if self.rendered_rev != self.rev and not last:
                            sess.add_tool_result(call["id"], "end refused: render the current appearance first.", is_error=True)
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
        log.info("%s tune attempt %d: generator %s after %d rounds; usage %s", self.row, attempt, "ended" if ended else "cut off", len(sess.rounds), sess.usage)
        return {"ended": ended, "rounds": len(sess.rounds), "summary": summary, "usage": sess.usage, "appearance": self.appearance(), "render": self.last_render}

    def verify(self, attempt: int, gen: dict) -> dict:
        vdir = self.out / f"attempt_{attempt}"
        system = ("You verify the appearance of a 3D reconstruction of an orchard row against the photographs it was built from: lighting, sky, ground "
                  "and bark only; the geometry is fixed. Reject only "
                  "for clear failures the agent can act on: under- or over-exposure; the sky's colour, brightness or gradient clearly wrong; shadows on the "
                  "ground in the render where the photo has none, or missing / in another direction / much longer or shorter than the photo's; the ground's "
                  "colour clearly wrong near or far; the wood clearly too dark, too light or the wrong hue; a regression."
                  " Each sheet shows the photograph (left) and the render from the same camera (right). Respond with ONLY a JSON object:\n"
                  '{"visual_difference": str, "approved": bool, "edit_suggestion": str, "approval_checklist": [{"id": str, "requirement": str, '
                  '"status": "pending"|"done", "evidence": str}], "problem_images": [{"path": str, "note": str}], '
                  '"suggested_fixes": [{"issue_id": str, "fix_summary": str, "implementation_hint": str, "priority": "high"|"medium"|"low"}], '
                  '"regression_check": str}. Keep it under 600 words.')
        sess = vlm.Session(system, [], vdir / "verifier.jsonl", model=self.model, max_tokens=8000)
        ren = gen.get("render") or {}
        sess.add_text(f"Row {self.row}, attempt {attempt}. Appearance: {json.dumps(gen['appearance'])}. Errors on the rendered frames: {ren.get('mean')}.\n"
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


def start_state(row: str, background: str, restore: bool) -> None:
    """The state every tune starts from. ``agents/tune/start.json`` holds ``background/<name>.json`` and
    ``appearance.json`` as they were before the agent changed them (the agent marks the record ``tuned`` when it writes).
    With ``restore`` both are put back when the record on disk is tuned. Without it they are saved when it is not."""
    snap = config.agent_dir(row, "tune") / "start.json"
    rec = bg.load(row, background)
    if rec is None:
        return                      # no background yet: ``TuneAgent`` raises with the reason
    if restore:
        if rec.get("tuned"):
            if not snap.exists():
                raise RuntimeError(f"{row}: background/{background}.json carries an earlier tune's changes and {snap} is missing; run the background stage again")
            s = json.loads(snap.read_text())
            bg.record_path(row, background).write_text(json.dumps(s["rec"], indent=1))
            bg.save_appearance(row, s["fg"])
            log.info("%s: tune starts again from the background stage's record (an earlier tune's changes are dropped)", row)
    elif not rec.get("tuned"):
        snap.parent.mkdir(parents=True, exist_ok=True)
        snap.write_text(json.dumps({"rec": rec, "fg": bg.load_appearance(row)}, indent=1))


def run(row: str, scene_name: str = config.FINAL_SCENE, attempts: int = ATTEMPTS, model: str = vlm.DEFAULT_MODEL, force: bool = False) -> dict:
    """Extract the materials (the bark and every ground layer, with Material Palette), then tune the scene on the default
    background against the photographs in up to ``attempts`` attempts. ``appearance.json`` then serves every scene."""
    from ml_tuning import material
    background = scene.parse_name(scene_name)[1]
    start_state(row, background, restore=True)
    material.extract_all(row, force=force)
    start_state(row, background, restore=False)
    agent = TuneAgent(row, scene_name=scene_name, model=model, force=force)
    feedback, best, history = None, None, []
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        gen = agent.run_generator(attempt, feedback)
        if agent.rendered_rev != agent.rev or agent.last_render is None or agent.last_render["n"] != min(FRAMES, len(agent.cams)):
            agent.render(FRAMES)                    # every attempt is scored, and judged, on the same FRAMES frames
            gen["render"] = agent.last_render
        verdict = agent.verify(attempt, gen)
        score = agent.last_render["score"]
        entry = {"attempt": attempt, "appearance": agent.appearance(), "score": score, "errors": agent.last_render["mean"], "approved": bool(verdict.get("approved")),
                 "rounds": gen["rounds"], "summary": gen["summary"], "usage": gen["usage"], "seconds": round(time.time() - t0)}
        history.append(entry)
        log.info("%s tune attempt %d: score %.1f %s, verifier %s (%d s)", row, attempt, score, agent.last_render["mean"], "approved" if entry["approved"] else "rejected", entry["seconds"])
        if best is None or entry["approved"] or (score < best[0] and not best[3]):
            best = (score, attempt, json.loads(json.dumps({"rec": agent.rec, "fg": agent.fg})), entry["approved"])   # an approved attempt beats a better score
        if entry["approved"]:
            break
        feedback = verdict
    if best and best[1] != history[-1]["attempt"]:
        agent.rec, agent.fg = best[2]["rec"], best[2]["fg"]
    if history:
        agent.fg["tuned"] = True                  # the foreground's materials were compared with the photographs
    agent._save()
    scene.compose(row, scene_name)
    out = {"row": row, "scene": scene_name, "model": model, "background": agent.bg_name, "attempts": history, "best_attempt": best[1] if best else None}
    (agent.out / "agent.json").write_text(json.dumps(out, indent=1))
    return out
