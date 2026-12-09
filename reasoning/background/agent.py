"""The background agent in default mode: the background measured from the frames.

The generator sets the hypotheses of the measurement in ``reasoning.background.measure`` (the sky rule, the sun, the
shadow removal and the far band), runs it, inspects its products and declares the ground layers. A verifier judges
the products against the frames. An approved attempt is kept, otherwise the one with the fewest pending checklist
items. The generative mode is ``reasoning.background.generative``.

Tools: look, set_params, measure, ground_layers, set_layers, end. The agent works in the row frame on the
reconstruction's cameras. Outputs: ``outputs/<row>/agents/background/`` and ``background/default.json``.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from reasoning.background import measure as bg

from argo import config, layers

from reconstruction import recon
from argo import vlm

log = logging.getLogger("argo.agent.background")

ATTEMPTS = 2    #: generator / verifier attempts
MAX_ROUNDS = vlm.MAX_ROUNDS
PREVIEW_W = 1400    #: width of the preview images shown to the agent (px)

TOOLS = [
    {"name": "look", "description": "Show n frames spread along the walk (photo | sky mask under the current rule, blue tint | image layers: wood grey, sky blue, post orange, wire yellow, ground brown) with per-frame statistics. Use it first, and again after changing the sky rule.",
     "input_schema": {"type": "object", "properties": {"n": {"type": "integer", "default": 4, "minimum": 1, "maximum": 6}}}},
    {"name": "set_params", "description": "Set the hypotheses of the measurement (only the fields given change). sky_method: blue (clear blue sky: blue, bright, smooth pixels), bright (overcast or white sky: bright, unsaturated pixels connected to the top of the frame), layers (keep the image layers as they are); sky_v_min / sky_s_max tune 'bright'. shadow_removal: lift cast shadows out of the ground texture (true when the sun casts them; false under overcast light, or the texture is bleached). shadow_ratio: a texel darker than this fraction of its 1 m neighbourhood is shadow (0.7). sun_mode: fixed (a sun at sun_azimuth_deg, from +x along the row towards +y, and sun_elevation_deg: read them off the cast shadows of the posts on the ground), none (no sun: overcast). band_lo / band_hi: the elevation band (deg) above the horizon kept as the distant backdrop in the sky map (off by default, 0 to 0: the lowest photographed sky reaches the horizon). The band is the median of everything that is not sky there, so under a clear sky it smears a dark tree line and bright haze into a mauve stripe: leave it off; set it (e.g. -0.5 to 2.5) only under an overcast sky where a dark, even tree line fills the horizon.",
     "input_schema": {"type": "object", "properties": {
         "sky_method": {"type": "string", "enum": ["blue", "bright", "layers"]}, "sky_v_min": {"type": "number"}, "sky_s_max": {"type": "number"},
         "shadow_removal": {"type": "boolean"}, "shadow_ratio": {"type": "number"},
         "sun_mode": {"type": "string", "enum": ["fixed", "none"]}, "sun_azimuth_deg": {"type": "number"}, "sun_elevation_deg": {"type": "number"},
         "band_lo": {"type": "number"}, "band_hi": {"type": "number"}}}},
    {"name": "measure", "description": "Run the measurement under the current hypotheses: terrain (plane, residual rms, cells), ground texture (orthophoto; seen fraction; shadow fraction), the shadow mask with the sun direction drawn from each post base, the sky map. Returns previews and statistics.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "ground_layers", "description": "The colour classes of the measured ground texture (k-means on the orthophoto's seen texels, k classes, brightest first): per class its mean colour, share of the ground, luminance and coherence (the share of the class in its largest connected patch), the luminance contrast between the classes, and a preview of the orthophoto beside the class map. Needs measure.",
     "input_schema": {"type": "object", "properties": {"k": {"type": "integer", "default": 3, "minimum": 2, "maximum": 6}}}},
    {"name": "set_layers", "description": "Declare the ground's layers from the classes: a base ground and one layer per material lying on it (snow, mulch, a weed mat, straw, a grass lane); an empty list is one uniform ground. Each layer: name, the class ids it is made of, kind (ground: the base, everywhere no other layer is; cover: a material on top of it), roughness and specular of its surface, a note. An empty list declares one uniform ground.",
     "input_schema": {"type": "object", "properties": {"layers": {"type": "array", "items": {"type": "object", "properties": {
         "name": {"type": "string"}, "classes": {"type": "array", "items": {"type": "integer"}}, "kind": {"type": "string", "enum": ["ground", "cover"]},
         "roughness": {"type": "number"}, "specular": {"type": "number"}, "note": {"type": "string"}}, "required": ["name", "classes", "kind"]}}}, "required": ["layers"]}},
    {"name": "end", "description": "Finish. Refused until the current hypotheses were measured and the layers were set (set_layers).",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]

SET_PARAMS_FIELDS = next(t for t in TOOLS if t["name"] == "set_params")["input_schema"]["properties"]   #: what set_params accepts


SYSTEM = """You reconstruct the background of a 3D orchard scene (terrain, ground texture, sky, sun) from an image sequence walked along a row, so that renders from the filmed cameras match the photographs. The measurements are tools; your job is the reasoning they cannot do: look at the frames and decide the hypotheses they rest on.

Decide, from the photographs: Is the sky clear blue, overcast, or mixed (sky rule; whether a sun exists)? Are there cast shadows on the ground, and are they crisp (shadow removal, sun from shadows) or absent (no sun, no removal)? Is the sun's direction plausible once measured (the drawn shadow direction must match the shadows you see at the post bases)? Where is the distant backdrop: the next rows, a tree line, buildings, a hill (the far band)?

What lies on the ground: the orthophoto is one texture, but the ground is often several materials. If the ground texture shows regions of clearly different colour and brightness with coherent shapes, that is a cover lying on the ground, not one surface: snow over soil, mulch or a weed mat in a strip under the trees, straw, a grass lane beside bare soil. Each cover reflects light differently (snow bright and slightly glossy, mulch dark and matte, a mat flat and dull) so declare it as a layer of its own (set_layers): its material is extracted from its own texels and textures its part of the terrain. Speckle, gradual shading, wet patches and cast shadows are one surface: a class with low coherence or a small share, or a dark class that only follows the trees and posts, is not a cover. Decide from the class map and the frames together.

Workflow: look, set the hypotheses, measure, inspect the previews (the shadow mask with the sun direction; the orthophoto for bleaching, holes or sky leaking in; the sky map for the wrong colour or horizon), correct and measure again if needed; ground_layers, then set_layers (one uniform ground, or a base and the materials lying on it; each layer's material is extracted from its photographed texels); then end with a summary stating the sky type, the sun decision, the ground's layers and why. Do not loop on tiny changes: at most two measure rounds unless a preview shows a clear defect."""


class BackgroundAgent:
    def __init__(self, row: str, out_dir: Path | None = None, model: str = vlm.DEFAULT_MODEL):
        self.row, self.model = row, model
        self.params: dict = bg.merged_params(None)
        self.cams, self.shift = bg._frames(row, None)
        self.out = out_dir or config.agent_dir(row, "background")
        self.out.mkdir(parents=True, exist_ok=True)
        self.attempt_dir = self.out
        self.params_rev, self.measured_rev = 0, -1
        self.rec: dict | None = None
        self.last_measure: dict | None = None
        self.classes: dict | None = None
        self.layers_read = False
        layers.ensure(row, None)

    # ------------------------------------------------------------------ tools
    def _pick(self, n: int) -> list:
        return [self.cams[int(i)] for i in np.linspace(0, len(self.cams) - 1, min(n, len(self.cams))).round()]

    def look(self, n: int = 4, tag: str = "look") -> tuple[str, list]:
        lines, images = [], []
        info = recon.layout(config.fit_capture(self.row))
        lines.append(f"Capture {config.fit_capture(self.row)} ({config.ROWS[self.row]['frames']}): {len(self.cams)} frames; "
                     f"posts: {len(info['posts'])}, "
                     f"anchors: {len(info.get('anchors', []))}, wires: {len(info['wires'])}; camera height {info.get('camera_height_m', 0):.2f} m.")
        lines.append(f"Current hypotheses: {json.dumps(self.params)}")
        palette = np.array([[120, 120, 120], [220, 160, 60], [40, 120, 230], [60, 220, 230], [60, 90, 140]], np.uint8)   # BGR: wood, sky, post, wire, ground
        for j, cam in enumerate(self._pick(n)):
            photo = cv2.imread(str(recon.frames_dir(cam["capture"]) / cam["frame"]))
            lay = layers.load(self.row, cam["name"])
            if photo is None or lay is None:
                continue
            plane = (self.rec or {}).get("ground", {}).get("plane")
            v = bg._view(self.row, cam, self.params["sky"], plane)
            if v is not None:
                lay = v[1]
            m = lay == 1
            over = photo.copy()
            over[m] = (0.4 * over[m] + 0.6 * np.array([255, 120, 0])).astype(np.uint8)
            lab = palette[np.clip(lay, 0, 4)]
            hsv = cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)
            top = slice(0, photo.shape[0] // 5)
            b, g, r = [photo[top, :, c].astype(float).mean() for c in range(3)]
            stats = (f"frame {cam['frame']}: sky (current rule) {100 * m.mean():.0f} %, layers: sky {100 * (lay == 1).mean():.0f} %, wood {100 * (lay == 0).mean():.0f} %, "
                     f"ground {100 * (lay == 4).mean():.0f} %; top fifth: brightness {hsv[top, :, 2].mean() / 255:.2f}, saturation {hsv[top, :, 1].mean() / 255:.2f}, "
                     f"blue minus red {(b - r) / 255:+.2f}")
            lines.append(stats)
            s = 360 / photo.shape[0]
            panels = [cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for x in (photo, over, lab)]
            sheet = np.concatenate(panels, axis=1)
            cv2.putText(sheet, cam["frame"], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            path = self.attempt_dir / "look" / f"{tag}_{j}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
            images.append((f"{cam['frame']}: photo | sky under the current rule (blue tint) | image layers", path))
        return "\n".join(lines), images

    def set_params(self, inp: dict) -> tuple[str, list]:
        sky_before = dict(self.params["sky"])
        unknown = sorted(set(inp) - set(SET_PARAMS_FIELDS))
        if unknown:                         # any other key would set a hypothesis the tool does not offer
            return f"unknown fields {unknown}; set_params takes {list(SET_PARAMS_FIELDS)}", []
        upd = {"sky": {}, "sun": {}}
        for k, v in inp.items():
            if v is None:
                continue
            if k.startswith("sky_"):
                upd["sky"][k[len("sky_"):]] = v
            elif k.startswith("sun_"):
                upd["sun"][k[len("sun_"):]] = v
            elif k == "band_lo":
                upd["band_deg"] = [v, self.params["band_deg"][1]]
            elif k == "band_hi":
                upd.setdefault("band_deg", list(self.params["band_deg"]))
                upd["band_deg"][1] = v
            else:
                upd[k] = v
        if upd.get("sun", {}).get("mode") == "fixed" and (upd["sun"].get("azimuth_deg") is None or upd["sun"].get("elevation_deg") is None):
            if self.params["sun"].get("azimuth_deg") is None:
                return "sun_mode fixed needs sun_azimuth_deg and sun_elevation_deg", []
        self.params = bg.merged_params({**self.params, **{k: v for k, v in upd.items() if not isinstance(v, dict)},
                                        "sky": {**self.params["sky"], **upd["sky"]},
                                        "sun": {**self.params["sun"], **upd["sun"]}})
        self.params_rev += 1
        images = []
        if self.params["sky"] != sky_before:
            _, images = self.look(2, tag=f"sky{self.params_rev}")
            images = images[:2]
        return f"hypotheses now: {json.dumps(self.params)}", images

    def measure(self) -> tuple[str, list]:
        t0 = time.time()
        self.rec = bg.measure(self.row, None, force=True, params=self.params)
        self.measured_rev = self.params_rev
        self.classes, self.layers_read = None, False
        d = self.attempt_dir / f"measure{self.params_rev}"
        d.mkdir(parents=True, exist_ok=True)
        images = []
        ortho = cv2.imread(self.rec["ortho"])
        s = PREVIEW_W / ortho.shape[1]
        cv2.imwrite(str(d / "ortho.jpg"), cv2.resize(ortho, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
        images.append(("ground texture (orthophoto; x along the row, the camera walked along the bottom edge)", d / "ortho.jpg"))
        shadow = cv2.imread(self.rec["shadow_mask"], cv2.IMREAD_GRAYSCALE)
        vis = cv2.cvtColor(shadow, cv2.COLOR_GRAY2BGR)
        vis[shadow > 0] = (0, 0, 200)
        box = self.rec["ground"]["box"]
        sun = self.rec.get("sun")
        for post in recon.layout(config.fit_capture(self.row))["posts"]:
            b = np.asarray(post["base"]) + self.shift
            c, r = int((b[0] - box[0]) / bg.TEXEL_M), int((box[3] - b[1]) / bg.TEXEL_M)
            cv2.circle(vis, (c, r), 8, (0, 255, 0), 2)
            if sun:
                az = np.radians(float(sun["azimuth_deg"]) + 180.0)
                L = (post["top"][2] - post["base"][2]) / max(np.tan(np.radians(float(sun["elevation_deg"]))), 1e-3) / bg.TEXEL_M
                cv2.line(vis, (c, r), (int(c + L * np.cos(az)), int(r - L * np.sin(az))), (0, 255, 255), 2)
        cv2.imwrite(str(d / "shadow.jpg"), cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
        images.append(("shadow mask (red) with each post base (green circle) and the shadow its measured sun would cast (yellow line)", d / "shadow.jpg"))
        env = cv2.imread(self.rec["sky"], cv2.IMREAD_UNCHANGED)
        tone = np.clip(env, 0, 1) ** (1 / 2.2)
        cv2.imwrite(str(d / "sky.jpg"), cv2.resize((tone * 255).astype(np.uint8), (1024, 512), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
        images.append(("sky map (lat-long: zenith at the top, horizon at mid height; one colour per elevation, from the frames' sky and the far band)", d / "sky.jpg"))
        g, e = self.rec["ground"], self.rec["environment"]
        text = (f"measured in {time.time() - t0:.0f} s. Terrain: plane z = {g['plane'][0]:.3f} {g['plane'][1]:+.4f} x {g['plane'][2]:+.4f} y, "
                f"{g['cells']} cells, residual {g['rms_m'] * 100:.1f} cm rms, {g['outlier_cells']} outlier cells. Ground texture: {100 * g['seen_fraction']:.0f} % of the box seen, "
                f"shadow fraction {100 * g['shadow_fraction']:.1f} % ({'removed' if self.params['shadow_removal'] else 'kept'}), mean colour (linear RGB) {g['mean_rgb']}. "
                f"Sky map: one colour per elevation from {e['sky_pixels']} sky pixels of {e['views']} views ({e['sky_rows']} elevation rows seen, {e['band_rows']} far-band rows), zenith {e['zenith_rgb']}, horizon {e['horizon_rgb']}. "
                f"Sun: {sun if sun else 'none'}; sun strength {self.rec['sun_intensity']}.")
        self.last_measure = {"text": text, "sheets": [str(p) for _, p in images], "params_rev": self.params_rev}
        return text, images

    def ground_layers(self, k: int = 3, tag: str = "layers") -> tuple[str, list]:
        if self.rec is None or self.measured_rev != self.params_rev:
            return "measure first", []
        ortho8 = cv2.imread(self.rec["ortho"])
        lin = bg.to_linear(ortho8)
        seen_img = cv2.imread(self.rec.get("seen", ""), cv2.IMREAD_GRAYSCALE) if self.rec.get("seen") else None
        seen = seen_img > 0 if seen_img is not None else np.ones(lin.shape[:2], bool)     # Only the photographed texels. The rest carries the mean colour.
        self.classes = bg.ground_classes(lin, seen, k=k)
        d = self.attempt_dir / f"layers{self.params_rev}"
        d.mkdir(parents=True, exist_ok=True)
        vis = bg.class_preview(ortho8, self.classes["labels"], self.classes["classes"])
        s = PREVIEW_W / vis.shape[1]
        path = d / f"{tag}_k{k}.jpg"
        cv2.imwrite(str(path), cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
        self.layers_read = True
        lines = [f"{k} colour classes of the ground texture (brightest first); luminance contrast brightest / darkest = {self.classes['contrast']}:"]
        for c in self.classes["classes"]:
            lines.append(f"  class {c['id']}: {100 * c['fraction']:.0f} % of the ground, mean colour sRGB {c['mean_srgb']}, luminance {c.get('luminance', 0):.3f}, "
                         f"coherence {c['coherence']:.2f} in {c.get('patches', 0)} patches")
        lines.append("A coherent class with a colour of its own over a good share of the ground is a cover; declare the layers with set_layers.")
        return "\n".join(lines), [("the orthophoto | its colour classes (numbered; the camera walked along the bottom edge)", path)]

    def set_layers(self, layers: list) -> tuple[str, list]:
        if self.classes is None:
            return "ground_layers first", []
        t0 = time.time()
        try:
            self.rec = bg.set_layers(self.row, self.rec, self.classes["labels"], layers)
        except Exception as e:      # noqa: BLE001 - the agent reads the failure (a layer without photographed texels) and redeclares
            return f"set_layers failed: {e}", []
        text = f"layers set in {time.time() - t0:.0f} s (their materials are extracted from their texels by the tune stage): " + "; ".join(
            f"{lay['name']} ({lay['kind']}, classes {lay['classes']}, {100 * lay['fraction']:.0f} % of the box, a fully photographed {lay['window_m']:g} m window for its material)"
            for lay in self.rec["layers"])
        return text, []

    # ------------------------------------------------------------------ the generator session
    def run_generator(self, attempt: int, feedback: dict | None) -> dict:
        self.attempt_dir = self.out / f"attempt_{attempt}"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        sess = vlm.Session(SYSTEM, TOOLS, self.attempt_dir / "generator.jsonl", model=self.model)
        sess.add_text(f"Row {self.row}. Budget: {MAX_ROUNDS} rounds. Start with look.")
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
                sess.add_text("Use the tools: look, set_params, measure, ground_layers, set_layers, end.")
                continue
            for call in calls:
                if ended:
                    sess.add_tool_result(call["id"], "session already ended", is_error=True)
                    continue
                name, inp = call["name"], call["input"] or {}
                try:
                    if name == "look":
                        t, im = self.look(int(inp.get("n", 4)), tag=f"r{rnd + 1}")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_params":
                        t, im = self.set_params(inp)
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "measure":
                        t, im = self.measure()
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "ground_layers":
                        t, im = self.ground_layers(int(inp.get("k", 3)), tag=f"r{rnd + 1}")
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_layers":
                        text, images = self.set_layers(inp.get("layers", []))
                        sess.add_tool_result(call["id"], text, images)
                    elif name == "end":
                        why = "measure the current hypotheses first" if self.measured_rev != self.params_rev else "set the layers first (set_layers)" if not (self.rec or {}).get("layers") else ""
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
        log.info("%s background attempt %d: generator %s after %d rounds; usage %s", self.row, attempt, "ended" if ended else "cut off", len(sess.rounds), sess.usage)
        return {"ended": ended, "rounds": len(sess.rounds), "summary": summary, "usage": sess.usage, "params": self.params,
                "measure": self.last_measure, "sun": (self.rec or {}).get("sun"), "layers": (self.rec or {}).get("layers")}

    def verify(self, attempt: int, gen: dict) -> dict:
        vdir = self.out / f"attempt_{attempt}"
        system = ("You verify the background an agent measured for a 3D reconstruction of an orchard row from the photographs it was built from: "
                  "the ground texture (an orthophoto of the ground, the camera walked along its bottom edge), the shadow mask with the sun direction drawn "
                  "from each post, and the sky map (lat-long). Judge them against the frames shown (photo | sky under the chosen rule | image layers). "
                  "Reject only for clear failures the agent can act on: a sky rule that takes snow or bleached ground for sky, or misses the sky; a sun "
                  "where the photographs show an overcast sky with no cast shadows, or none where crisp shadows run on the ground; a sun direction that "
                  "disagrees with the shadows; shadow removal that bleached the texture or left stripes; sky leaking into the ground texture; a sky map "
                  "with the wrong colour or horizon; a cover on the ground (snow, mulch, a mat, a grass lane) that the frames show but no layer declares, or a layer "
                  "declared for speckle or shadow that is one surface. Inside the row's box the scene shows the orthophoto itself; the layers' materials "
                  "fill what no frame saw and the field beyond, so a missing layer matters there, not under the trees. Respond with ONLY a JSON object:\n"
                  '{"visual_difference": str, "approved": bool, "edit_suggestion": str, "approval_checklist": [{"id": str, "requirement": str, '
                  '"status": "pending"|"done", "evidence": str}], "problem_images": [{"path": str, "note": str}], '
                  '"suggested_fixes": [{"issue_id": str, "fix_summary": str, "implementation_hint": str, "priority": "high"|"medium"|"low"}], '
                  '"regression_check": str}. Keep it under 700 words.')
        sess = vlm.Session(system, [], vdir / "verifier.jsonl", model=self.model, max_tokens=8000)
        chk = gen.get("measure") or {}
        sess.add_text(f"Row {self.row}, attempt {attempt}. Hypotheses chosen: {json.dumps(gen['params'])}. Sun: {gen.get('sun')}. Ground layers: {json.dumps(gen.get('layers'))}.\n"
                      f"Measurement: {chk.get('text')}\nGenerator's summary: {gen.get('summary', '')}\nThe frames the agent looked at, then the measured products, follow.")
        _, looks = self.look(3, tag=f"verify{attempt}")
        for _, p in looks:
            sess.add_image(p, Path(p).name)
        for p in chk.get("sheets", []):
            sess.add_image(p, Path(p).name)
        text, _ = sess.step()
        try:
            verdict = vlm.json_block(text, keys=("approved", "visual_difference"))
        except ValueError:
            verdict = {"approved": False, "visual_difference": text[:500], "approval_checklist": [], "problem_images": [], "suggested_fixes": []}
        for pi in verdict.get("problem_images", []):
            name = Path(str(pi.get("path", ""))).name
            match = [p for p in chk.get("sheets", []) if Path(p).name == name]
            pi["path"] = match[0] if match else None
        verdict["usage"] = sess.usage
        (vdir / "verdict.json").write_text(json.dumps(verdict, indent=1))
        return verdict


ASSET_FILES = ("default.json", "terrain.npz", "ortho.png", "sky.hdr", "shadow_mask.png", "seen.png")


def _snapshot_assets(row: str, attempt_dir: Path) -> None:
    """Copy the background record, the files it points to and the ground layers into the attempt's folder."""
    d = attempt_dir / "background"
    d.mkdir(parents=True, exist_ok=True)
    for name in ASSET_FILES:
        src = bg.out_dir(row) / name
        if src.exists():
            shutil.copy(src, d / name)
    for sub in ("layers",):          # the materials belong to the tune stage
        src = bg.out_dir(row) / sub
        if (d / sub).exists():
            shutil.rmtree(d / sub)
        if src.exists():
            shutil.copytree(src, d / sub)


def _restore_assets(row: str, attempt_dir: Path) -> None:
    """Put an attempt's record, files and layers back as the row's background (the record's paths name these files)."""
    d = attempt_dir / "background"
    for name in ASSET_FILES:
        if (d / name).exists():
            shutil.copy(d / name, bg.out_dir(row) / name)
    for sub in ("layers",):          # the materials belong to the tune stage
        dst = bg.out_dir(row) / sub
        if dst.exists():
            shutil.rmtree(dst)
        if (d / sub).exists():
            shutil.copytree(d / sub, dst)


def run(row: str, attempts: int = ATTEMPTS, model: str = vlm.DEFAULT_MODEL) -> dict:
    agent = BackgroundAgent(row, model=model)
    feedback, best, history = None, None, []
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        gen = agent.run_generator(attempt, feedback)
        had_layers = bool((agent.rec or {}).get("layers"))
        if agent.rec is None or agent.measured_rev != agent.params_rev:
            agent.measure()                       # the session ended on hypotheses it never measured
            gen["measure"] = agent.last_measure
        fallback = None
        if not agent.rec.get("layers"):          # one uniform ground
            fallback = ("the agent's layers were declared before its last set_params and are lost: one uniform ground" if had_layers
                        else "the agent declared no layers: one uniform ground")
            log.warning("%s background attempt %d: %s", row, attempt, fallback)
            agent.ground_layers()
            agent.set_layers([])
        verdict = agent.verify(attempt, gen)
        _snapshot_assets(row, agent.out / f"attempt_{attempt}")
        n_pending = sum(1 for c in verdict.get("approval_checklist", []) if c.get("status") != "done")
        entry = {"attempt": attempt, "params": agent.params, "sun": (agent.rec or {}).get("sun"), "approved": bool(verdict.get("approved")), "pending": n_pending,
                 "rounds": gen["rounds"], "summary": gen["summary"], "usage": gen["usage"], "seconds": round(time.time() - t0),
                 "layers_fallback": fallback}
        history.append(entry)
        log.info("%s background attempt %d: sun %s, verifier %s (%d s)", row, attempt, entry["sun"], "approved" if entry["approved"] else "rejected", entry["seconds"])
        if best is None or entry["approved"] or n_pending < best[0]:
            best = (0 if entry["approved"] else n_pending, attempt)
        if entry["approved"]:
            break
        feedback = verdict
    if best and best[1] != history[-1]["attempt"]:
        _restore_assets(row, agent.out / f"attempt_{best[1]}")
    out = {"row": row, "model": model, "attempts": history, "best_attempt": best[1] if best else None}
    (agent.out / "agent.json").write_text(json.dumps(out, indent=1))
    return out
