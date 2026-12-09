"""The background agent in generative mode: a background composed to a text prompt.

The generator composes the background from Poly Haven assets (``reasoning.background.library``): a sky HDRI, the ground
textures and the sun. The terrain stays the row's own (``measure.generative_terrain``). The verifier judges the renders
against the request, not against the frames. An approved attempt is kept, otherwise the one with the fewest pending
checklist items.

Tools: search, preview, set_sky, set_ground, set_light, render, end. Outputs: ``outputs/<row>/agents/background_<name>/``,
``background/<name>.json`` and the scene ``scenes/<trees>_<name>/``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from reasoning.background import measure as bg, library

from argo import config, render as render_mod, scene
from argo import vlm

log = logging.getLogger("argo.agent.generative")

ATTEMPTS = 2    #: generator / verifier attempts
MAX_ROUNDS = vlm.MAX_ROUNDS
FRAMES = 3              #: frames rendered per render call
PREVIEW_MAX = 6    #: previews of each kind (skies, grounds) per preview call
SHEET_H = 480    #: height of a render shown to the agent (px)

#: Growth stage -> (background name, request): the background generated for trees grown to that stage when none is named.
SEASONS = {
    "bud_break": ("early_spring", "early spring at bud break: the snow has gone, the alley is bare wet soil with the first green, soft light"),
    "bloom": ("spring", "spring at full bloom: fresh green grass in the alley, a clear mild day"),
    "harvest": ("autumn", "early autumn at harvest: dry grass and some fallen leaves in the alley, warm afternoon light"),
}

TOOLS = [
    {"name": "search", "description": "Search Poly Haven: kind skies (outdoor HDRIs; their attributes say weather clear / partly_cloudy / overcast / fog, time_of_day, season, sky_view open or obstructed by a landscape; 'pure skies' maps have no landscape and blend best with the row's own terrain) or grounds (terrain textures: snow, mud, soil, grass, leaves, gravel, sand). Plain language works: Poly Haven's own semantic search ranks the hits (best first), followed by the assets whose name, tags, categories, attributes or description contain every word of the query; up to 25 hits.",
     "input_schema": {"type": "object", "properties": {"kind": {"type": "string", "enum": ["skies", "grounds"]}, "query": {"type": "string"}}, "required": ["kind", "query"]}},
    {"name": "preview", "description": "Previews of up to %d skies (tone-mapped panoramas) and ground textures (rendered swatches), by id." % PREVIEW_MAX,
     "input_schema": {"type": "object", "properties": {"skies": {"type": "array", "items": {"type": "string"}}, "grounds": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "set_sky", "description": "The HDRI on the dome, by id (downloaded at 4k, a few seconds). The sun follows it: where the map has a sun, a sun light is placed there; an overcast map gets none. The dome starts at a fixed strength (1000); set_light adjusts.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "set_ground", "description": "The ground texture, by id (downloaded at 2k): every layer of the terrain, or only the layers named (the measured background's partition of the ground, e.g. the strip under the trees and the alley).",
     "input_schema": {"type": "object", "properties": {"material": {"type": "string"}, "layers": {"type": "array", "items": {"type": "string"}}}, "required": ["material"]}},
    {"name": "set_light", "description": "The lighting: dome_intensity (the sky light's strength; 1000 by default), sun_intensity (a distant light; 0 for no sun; judge its strength by the shadows in the render), sun_azimuth_deg (from +x along the row towards +y) and sun_elevation_deg. Only the fields given change.",
     "input_schema": {"type": "object", "properties": {"dome_intensity": {"type": "number"}, "sun_intensity": {"type": "number"}, "sun_azimuth_deg": {"type": "number"}, "sun_elevation_deg": {"type": "number"}}}},
    {"name": "render", "description": "Compose the row on the current background and render n frames from the filmed cameras through Isaac (about 10 s a frame).",
     "input_schema": {"type": "object", "properties": {"n": {"type": "integer", "default": FRAMES, "minimum": 1, "maximum": 6}}}},
    {"name": "end", "description": "Finish with the current background. Refused until render ran after the last change.",
     "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]

SYSTEM = """You make the background of a 3D orchard scene to a request: a season, the weather, the time of day, or anything the request says. The orchard row itself (the trees, the trellis, the terrain's shape) was reconstructed from photographs and is fixed; you choose what surrounds it from Poly Haven: the sky (an HDRI, which also lights the scene), the ground's materials, and the sun.

Workflow: read the request; search the skies with the words it implies (weather, time of day, season, 'pure sky') and the grounds (the surface a viewer should see); preview the few candidates that fit; set_sky and set_ground; render; look at the renders as a viewer would: does the season read at a glance (snow, green grass, dry grass, fallen leaves), does the light match the sky (a bright sun with crisp shadows under a clear map, soft light and no shadows under an overcast one), is the ground plausible for an orchard alley, is anything wrong (a sky whose landscape fights the terrain, a blown-out or dark render, a visible tiling pattern)? Fix with set_sky, set_ground, set_light and render again, then end with a summary naming the sky, the ground and the light and why they answer the request. Prefer pure-sky maps when the request does not need a landscape. Do not loop on tiny changes: two or three renders are enough."""


class GenerativeBackgroundAgent:
    def __init__(self, row: str, name: str, request: str, trees: str = "t0", refine_tag: str = config.REFINE_TAG,
                 out_dir: Path | None = None, model: str = vlm.DEFAULT_MODEL):
        self.row, self.name, self.request, self.trees, self.refine_tag, self.model = row, name, request, trees, refine_tag, model
        self.scene = config.scene_name(trees, name, refine_tag=refine_tag)      # the scene the agent renders: those trees on this background
        self.out = out_dir or config.agent_dir(row, f"background_{name}")
        self.out.mkdir(parents=True, exist_ok=True)
        self.attempt_dir = self.out
        self.skies, self.grounds = library.skies(), library.grounds()      # Poly Haven's catalogue (cached a week)
        if not self.skies or not self.grounds:
            raise RuntimeError("Poly Haven's catalogue is empty")
        self.choice: dict = {"sky": None, "ground": None, "layer_grounds": {}, "sun": None, "sun_intensity": None, "dome_intensity": None}
        self.rev, self.rendered_rev = 0, -1
        self.last_render: dict | None = None
        self.layers = bg.generative_terrain(row, name)[1]

    # ------------------------------------------------------------------ the choice
    def _write(self) -> dict:
        c = self.choice
        return bg.generative(self.row, self.name, self.request, c["sky"], c["ground"], c["layer_grounds"], c["sun"], c["sun_intensity"], c["dome_intensity"])

    def state(self) -> dict:
        c = self.choice
        return {"sky": c["sky"], "ground": c["ground"], "layer_grounds": c["layer_grounds"], "sun": c["sun"], "sun_intensity": c["sun_intensity"],
                "dome_intensity": c["dome_intensity"], "layers": [lay["name"] for lay in self.layers]}

    def search(self, kind: str, query: str) -> str:
        return library.catalog_text(kind, query)

    def preview(self, skies: list, grounds: list) -> tuple[str, list]:
        images, missing = [], []
        for n in skies[:PREVIEW_MAX]:
            p = library.thumbnail(n) if n in self.skies else None
            (images.append((f"sky {library.describe(self.skies[n])}", p)) if p else missing.append(n))
        for n in grounds[:PREVIEW_MAX]:
            p = library.thumbnail(n) if n in self.grounds else None
            (images.append((f"ground {library.describe(self.grounds[n])}", p)) if p else missing.append(n))
        return (f"{len(images)} previews" + (f"; unknown: {missing}" if missing else ""), images)

    def set_sky(self, name: str) -> str:
        if name not in self.skies:
            return f"unknown sky {name!r}; search lists ids"
        self.choice.update(sky=name, sun=None, sun_intensity=None, dome_intensity=None)     # the light follows the new map
        self.rev += 1
        found = library.sun_from_hdri(name)                 # downloads the map
        return f"sky {library.describe(self.skies[name])}; " + (f"its sun at azimuth {found['azimuth_deg']}, elevation {found['elevation_deg']}: a sun light goes there" if found else "no sun in the map: no sun light")

    def set_ground(self, material: str, layers: list | None = None) -> str:
        if material not in self.grounds:
            return f"unknown ground {material!r}; search lists ids"
        library.fetch_ground(material)
        names = [lay["name"] for lay in self.layers]
        if layers:
            bad = [n for n in layers if n not in names]
            if bad:
                return f"no layer {bad}; the terrain's layers are {names}"
            if self.choice["ground"] is None:
                self.choice["ground"] = material
            for n in layers:
                self.choice["layer_grounds"][n] = material
        else:
            self.choice["ground"], self.choice["layer_grounds"] = material, {}
        self.rev += 1
        return f"ground: {self.choice['ground']} on every layer" + (f", except {self.choice['layer_grounds']}" if self.choice["layer_grounds"] else "")

    def set_light(self, inp: dict) -> str:
        c = self.choice
        if c["sky"] is None:
            return "set_sky first"
        if inp.get("dome_intensity") is not None:
            c["dome_intensity"] = float(max(inp["dome_intensity"], 1.0))
        if inp.get("sun_intensity") is not None:
            c["sun_intensity"] = float(max(inp["sun_intensity"], 0.0))
        aimed = inp.get("sun_azimuth_deg") is not None or inp.get("sun_elevation_deg") is not None
        if aimed or (c["sun_intensity"] or 0) > 0:          # A sun the agent aims or switches on. Otherwise the map's own sun stays, or none.
            rec = self._current() if c["sun"] is None else None
            sun = dict(c["sun"] or (rec or {}).get("sun") or {"azimuth_deg": 225.0, "elevation_deg": 40.0, "source": "agent"})
            if inp.get("sun_azimuth_deg") is not None:
                sun["azimuth_deg"], sun["source"] = float(inp["sun_azimuth_deg"]) % 360.0, "agent"
            if inp.get("sun_elevation_deg") is not None:
                sun["elevation_deg"], sun["source"] = float(np.clip(inp["sun_elevation_deg"], 1.0, 89.0)), "agent"
            c["sun"] = sun
        if c["sun_intensity"] == 0:
            c["sun"] = None
        self.rev += 1
        return f"light: sun {c['sun']} intensity {c['sun_intensity']}, dome {c['dome_intensity']}"

    def _current(self) -> dict | None:
        """The record the current choice writes (None before a sky and a ground are chosen)."""
        if self.choice["sky"] is None or self.choice["ground"] is None:
            return None
        return self._write()

    # ------------------------------------------------------------------ render
    def render(self, n: int = FRAMES) -> tuple[str, list]:
        if self._current() is None:
            return "set_sky and set_ground first", []
        t0 = time.time()
        self.scene = scene.build_layout(self.row, trees=self.trees, background=self.name, refine_tag=self.refine_tag)["scene"]
        scene.compose(self.row, self.scene)
        cams, _ = bg._frames(self.row, self.scene)
        pick = [cams[int(i)] for i in np.linspace(0, len(cams) - 1, min(n, len(cams))).round()]
        rdir = render_mod.render(self.row, kinds=("frame",), names=[c["name"] for c in pick], every=1, scene=self.scene, force=True,
                                 renders_dir=render_mod.agent_renders(self.row, self.scene))
        d = self.attempt_dir / f"render{self.rev}"
        d.mkdir(parents=True, exist_ok=True)
        images = []
        for cam in pick:
            rgb = cv2.imread(str(rdir / f"{cam['name']}_rgb.png"))
            if rgb is None:
                continue
            s = SHEET_H / rgb.shape[0]
            sheet = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.putText(sheet, cam["frame"], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            path = d / f"{cam['name']}.jpg"
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
            images.append((f"{cam['frame']}: the row on the current background", path))
        self.last_render = {"n": len(images), "rev": self.rev, "sheets": [str(p) for _, p in images], "state": self.state()}
        self.rendered_rev = self.rev
        return f"rendered {len(images)} frames in {time.time() - t0:.0f} s with {json.dumps(self.state())}", images

    # ------------------------------------------------------------------ sessions
    def run_generator(self, attempt: int, feedback: dict | None) -> dict:
        self.attempt_dir = self.out / f"attempt_{attempt}"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        sess = vlm.Session(SYSTEM, TOOLS, self.attempt_dir / "generator.jsonl", model=self.model)
        sess.add_text(f"Row {self.row}. Request: {self.request}\nThe trees in the renders are those of the scene this background is for ({self.trees}); the ground beyond the row's box is the same terrain, level.\nThe terrain's layers: {[lay['name'] for lay in self.layers]} (one material for all is fine). "
                      f"Poly Haven: {len(self.skies)} outdoor skies, {len(self.grounds)} ground textures (search them). Current choice: {json.dumps(self.state())}. Budget: {MAX_ROUNDS} rounds.")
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
                sess.add_text("Use the tools: search, preview, set_sky, set_ground, set_light, render, end.")
                continue
            for call in calls:
                if ended:
                    sess.add_tool_result(call["id"], "session already ended", is_error=True)
                    continue
                name, inp = call["name"], call["input"] or {}
                try:
                    if name == "search":
                        sess.add_tool_result(call["id"], self.search(inp.get("kind", "skies"), str(inp.get("query", ""))))
                    elif name == "preview":
                        t, im = self.preview(inp.get("skies") or [], inp.get("grounds") or [])
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "set_sky":
                        sess.add_tool_result(call["id"], self.set_sky(str(inp.get("name", ""))))
                    elif name == "set_ground":
                        sess.add_tool_result(call["id"], self.set_ground(str(inp.get("material", "")), inp.get("layers")))
                    elif name == "set_light":
                        sess.add_tool_result(call["id"], self.set_light(inp))
                    elif name == "render":
                        t, im = self.render(int(inp.get("n", FRAMES)))
                        sess.add_tool_result(call["id"], t, im)
                    elif name == "end":
                        if self.rendered_rev != self.rev and not last:
                            sess.add_tool_result(call["id"], "end refused: render the current choice first.", is_error=True)
                        elif self._current() is None:
                            sess.add_tool_result(call["id"], "end refused: set_sky and set_ground first.", is_error=True)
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
        log.info("%s background %s attempt %d: generator %s after %d rounds; usage %s", self.row, self.name, attempt, "ended" if ended else "cut off", len(sess.rounds), sess.usage)
        return {"ended": ended, "rounds": len(sess.rounds), "summary": summary, "usage": sess.usage, "state": self.state(), "render": self.last_render}

    def verify(self, attempt: int, gen: dict, previous: dict | None = None) -> dict:
        vdir = self.out / f"attempt_{attempt}"
        system = ("You verify the background an agent chose for a 3D orchard scene against a request. The row (trees, trellis, the terrain's shape) comes "
                  "from photographs and is not judged; the sky, the ground material, the sun and the overall light are. Each image is a render from a filmed "
                  "camera. Judge as a viewer would: does the season, weather and time of day of the request read at a glance; is the ground plausible for "
                  "an orchard alley in that season; does the light agree with the sky (a sun and crisp shadows under a clear map, none under an overcast one); "
                  "is the exposure readable, neither blown out nor dark; are there artifacts an agent can fix (a sky whose landscape fights the terrain, a "
                  "tiling pattern on the ground, a horizon seam)? Do not reject for the trees' shape, the bark, the trellis, or details the request does not "
                  "ask for. Respond with ONLY a JSON object:\n"
                  '{"visual_difference": str, "approved": bool, "edit_suggestion": str, "approval_checklist": [{"id": str, "requirement": str, '
                  '"status": "pending"|"done", "evidence": str}], "problem_images": [{"path": str, "note": str}], '
                  '"suggested_fixes": [{"issue_id": str, "fix_summary": str, "implementation_hint": str, "priority": "high"|"medium"|"low"}], '
                  '"regression_check": str}. Keep it under 600 words.')
        sess = vlm.Session(system, [], vdir / "verifier.jsonl", model=self.model, max_tokens=8000)
        ren = gen.get("render") or {}
        text = f"Row {self.row}, attempt {attempt}. Request: {self.request}\nThe agent's choice: {json.dumps(gen.get('state'))}\nGenerator's summary: {gen.get('summary', '')}\nRenders follow."
        if previous and previous.get("approval_checklist"):
            text += ("\nYour checklist from the previous attempt follows. Keep every item: mark it done with evidence from these renders, or leave it pending; "
                     "approve only if nothing a defect depends on is pending:\n" + json.dumps(previous["approval_checklist"], indent=1))
        sess.add_text(text)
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


def run(row: str, name: str, request: str, attempts: int = ATTEMPTS, model: str = vlm.DEFAULT_MODEL, trees: str = "t0",
        refine_tag: str = config.REFINE_TAG) -> dict:
    """The generative background ``name`` for ``request``: generator and verifier, up to ``attempts``. The approved attempt's
    choice is kept, otherwise the one with the fewest pending checklist items. Writes ``background/<name>.json``."""
    agent = GenerativeBackgroundAgent(row, name, request, trees=trees, refine_tag=refine_tag, model=model)
    feedback, best, history = None, None, []
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        gen = agent.run_generator(attempt, feedback)
        if agent._current() is None:
            log.warning("%s background %s attempt %d: no sky or ground chosen", row, name, attempt)
            history.append({"attempt": attempt, "approved": False, "pending": 99, "state": agent.state(), "seconds": round(time.time() - t0)})
            continue
        if agent.rendered_rev != agent.rev or agent.last_render is None:
            t, _ = agent.render()
            gen["render"] = agent.last_render
        verdict = agent.verify(attempt, gen, feedback)
        n_pending = sum(1 for c in verdict.get("approval_checklist", []) if c.get("status") != "done")
        entry = {"attempt": attempt, "state": agent.state(), "approved": bool(verdict.get("approved")), "pending": n_pending,
                 "rounds": gen["rounds"], "summary": gen["summary"], "usage": gen["usage"], "seconds": round(time.time() - t0)}
        history.append(entry)
        log.info("%s background %s attempt %d: %s, verifier %s (%d s)", row, name, attempt, json.dumps(entry["state"]), "approved" if entry["approved"] else "rejected", entry["seconds"])
        if best is None or entry["approved"] or n_pending < best[0]:
            best = (0 if entry["approved"] else n_pending, attempt, json.loads(json.dumps(agent.choice)))
        if entry["approved"]:
            break
        feedback = verdict
    if best is None:
        raise RuntimeError(f"{row}: the generative background agent chose nothing for {request!r}")
    agent.choice = best[2]
    rec = agent._write()
    out = {"row": row, "name": name, "request": request, "model": model, "attempts": history, "best_attempt": best[1], "record": str(bg.record_path(row, name))}
    (agent.out / "agent.json").write_text(json.dumps(out, indent=1))
    log.info("%s background %s: %s (%s)", row, name, json.dumps({k: rec.get(k) for k in ("sky_name", "ground_material", "sun_intensity")}), "approved" if history[-1]["approved"] else "kept the best attempt")
    return out
