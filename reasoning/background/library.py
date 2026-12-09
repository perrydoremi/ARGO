"""Poly Haven as the library the generative background agent chooses from.

Its outdoor HDRIs (the sky, which also lights the scene) and its ground textures are read from the Poly Haven API
(https://polyhaven.com/our-api). The catalogue is cached for a week. Every asset the agent previews or chooses is
downloaded once into ``asset/polyhaven/``: thumbnails, HDRIs at 4k and a texture's albedo and normal at 2k.
``search`` ranks with the API's semantic search, then adds the word matches over the cached catalogue. Offline it
returns the word matches alone.

The API needs no key and the assets are CC0. Its terms (https://github.com/Poly-Haven/Public-API/blob/master/ToS.md)
require a User-Agent naming the software (``USER_AGENT``) and a visible credit to Poly Haven for what is shown from
the API (``CREDIT``, in the agent's catalogue lines and in every generated background record).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from argo import config

log = logging.getLogger("argo.library")

API = "https://api.polyhaven.com"
CDN = "https://cdn.polyhaven.com"
SITE = "https://polyhaven.com"
#: Poly Haven's terms: every request names the software in its User-Agent, and what is shown from the API carries ``CREDIT``.
USER_AGENT = os.environ.get("ARGO_POLYHAVEN_USER_AGENT", "ARGO/1.0")
CREDIT = "Poly Haven (polyhaven.com), CC0"
SEMANTIC_SEARCH = True                           #: rank with the API's /search (plain language). False: the word match only
CACHE = config.PROJECT_ROOT / "asset" / "polyhaven"   #: catalogues, thumbnails and the downloaded assets
CATALOG_MAX_AGE_S = 7 * 24 * 3600
HDRI_RES, TEXTURE_RES = "4k", "2k"
THUMB_PX = 256    #: catalogue thumbnail size (px)
TIMEOUT_S = 60    #: network timeout of a Poly Haven request (s)

#: Texture categories that make a ground for an orchard alley. A texture also counts with ``floor`` + ``outdoor`` + ``natural``.
GROUND_CATEGORIES = {"terrain", "snow", "sand", "gravel", "aerial"}
NOT_GROUND = {"wall", "bark", "roofing", "fabric", "indoor", "metal", "tiles", "brick", "plaster", "concrete", "asphalt", "cobblestone"}    #: texture categories never offered as ground
#: HDRI categories never offered as sky.
SKY_OUT = {"indoor", "studio", "artificial light"}

_catalogs: dict = {}


# ------------------------------------------------------------------ the API
def _get(url: str, timeout: float = TIMEOUT_S) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _download(url: str, out: Path) -> Path:
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(_get(url, timeout=600))
        tmp.replace(out)
    return out


def catalog(kind: str) -> dict:
    """Poly Haven's assets of ``kind`` (``hdris`` or ``textures``) as id -> record, cached for ``CATALOG_MAX_AGE_S``. Offline, a
    cache of any age serves."""
    if kind in _catalogs:
        return _catalogs[kind]
    p = CACHE / f"catalog_{kind}.json"
    fresh = p.exists() and time.time() - p.stat().st_mtime < CATALOG_MAX_AGE_S
    if not fresh:
        try:
            data = _get(f"{API}/assets?type={kind}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        except Exception as exc:  # noqa: BLE001
            if not p.exists():
                raise RuntimeError(f"Poly Haven's {kind} catalogue could not be fetched and none is cached: {exc}") from exc
            log.warning("Poly Haven %s catalogue not refreshed (%s); the cached one serves", kind, exc)
    _catalogs[kind] = json.loads(p.read_text())
    return _catalogs[kind]


def _as_list(v) -> list:
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else []


def _attrs(v: dict) -> dict:
    """An asset's structured attributes, each a list of words. An HDRI has weather, time_of_day, season, environment and
    sky_view. A texture has surface_use, origin, setting and condition."""
    attrs = v.get("attributes") if isinstance(v.get("attributes"), dict) else {}
    return {k: [str(x) for x in (val if isinstance(val, list) else [val])] for k, val in attrs.items() if k != "backplates"}


def asset_url(asset_id: str) -> str:
    """The asset's page on Poly Haven (the id is its slug), for the credit."""
    return f"{SITE}/a/{asset_id}"


def _item(asset_id: str, v: dict, kind: str) -> dict:
    attrs = _attrs(v)
    item = {"id": asset_id, "name": v.get("name") or asset_id, "tags": _as_list(v.get("tags")), "categories": _as_list(v.get("categories")),
            "category": str(v.get("category") or ""), "attributes": [f"{k}: {x}" for k, vals in attrs.items() for x in vals],
            "description": v.get("description") or "", "kind": kind, "url": asset_url(asset_id)}
    if kind == "textures":
        dims = v.get("dimensions") or [2000, 2000]
        item["tile_m"] = round(float(dims[0]) / 1000.0, 3)      # the API gives millimetres
    return item


def skies() -> dict:
    """id -> item of every outdoor Poly Haven HDRI (the ``environment`` attribute or the outdoor category, not a studio)."""
    out = {}
    for k, v in catalog("hdris").items():
        cats = set(_as_list(v.get("categories")))
        outdoor = "outdoor" in cats or "outdoor" in _attrs(v).get("environment", [])
        if outdoor and not cats & SKY_OUT and "artificial" not in _attrs(v).get("light_type", []):
            out[k] = _item(k, v, "hdris")
    return out


def grounds() -> dict:
    """id -> item of every Poly Haven texture that can be an orchard's ground: a terrain category, or a natural outdoor
    floor by category or by the ``surface_use`` / ``setting`` / ``origin`` attributes."""
    out = {}
    for k, v in catalog("textures").items():
        cats = set(_as_list(v.get("categories")))
        if cats & NOT_GROUND:
            continue
        a = _attrs(v)
        natural_floor = {"floor", "outdoor", "natural"} <= cats or ("floor" in a.get("surface_use", []) and "outdoor" in a.get("setting", []) and "natural" in a.get("origin", []))
        if cats & GROUND_CATEGORIES or natural_floor:
            out[k] = _item(k, v, "textures")
    return out


# ------------------------------------------------------------------ search and previews
def _text(item: dict) -> str:
    return " ".join([item["id"].replace("_", " "), item["name"], *item["tags"], *item["categories"], item["category"], *item["attributes"], item["description"]]).lower()


def _word_search(items: dict, query: str) -> list:
    """The items whose id, name, tags, categories, attributes or description contain every word of ``query``, ranked by how
    many words hit a tag, category or attribute."""
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if len(w) > 1]
    rows = []
    for item in items.values():
        text = _text(item)
        if not all(w in text for w in words):
            continue
        labels = " ".join([*item["tags"], *item["categories"], item["category"], *item["attributes"]]).lower()
        rows.append((sum(w in labels for w in words), item))
    rows.sort(key=lambda r: (-r[0], r[1]["id"]))
    return [item for _, item in rows]


def _api_search(kind: str, query: str) -> list | None:
    """The slugs the API's semantic search ranks for a plain-language ``query`` (best first). None offline or on an error."""
    t = "hdris" if kind == "skies" else "textures"
    try:
        data = json.loads(_get(f"{API}/search?q={urllib.parse.quote(query)}&t={t}", timeout=20))
        return [str(r["slug"]) for r in data.get("results", []) if isinstance(r, dict) and "slug" in r]
    except Exception as exc:  # noqa: BLE001
        log.warning("Poly Haven search unavailable (%s); matching words in the cached catalogue", exc)
        return None


def search(kind: str, query: str, limit: int = 25) -> list:
    """The items of ``kind`` (``skies`` or ``grounds``) for ``query``: the API's semantic ranking first, then the items
    that contain every word of the query and were not ranked. At most ``limit`` items."""
    items = skies() if kind == "skies" else grounds()
    ranked = _api_search(kind, query) if SEMANTIC_SEARCH else None
    out = [items[s] for s in (ranked or []) if s in items]
    seen = {it["id"] for it in out}
    out += [it for it in _word_search(items, query) if it["id"] not in seen]
    return out[:limit]


def describe(item: dict) -> str:
    """One line the agent reads: id, name, what the API says of it."""
    parts = [", ".join(item["attributes"])] if item["attributes"] else []
    parts.append(item["category"] or ", ".join(c for c in item["categories"] if c not in ("outdoor", "natural light", "nature", "natural", "floor", "skies", "all")))
    parts.append(", ".join(item["tags"][:8]))
    extra = f"; {item['tile_m']:g} m tile" if "tile_m" in item else ""
    return f"{item['id']}: {item['name']} ({'; '.join(p for p in parts if p)}{extra})"


def catalog_text(kind: str, query: str, limit: int = 25) -> str:
    """The search result as the agent reads it, one line per item, credited to Poly Haven."""
    total = len(skies() if kind == "skies" else grounds())
    hits = search(kind, query, limit=limit + 1)
    lines = [describe(it) for it in hits[:limit]]
    more = f"\n... more than {limit}; add words to narrow" if len(hits) > limit else ""
    return f"{len(lines)} of {total} {kind} match {query!r} ({CREDIT}; best match first):\n" + "\n".join(lines) + more


def thumbnail(asset_id: str) -> Path | None:
    """A preview of an asset (``THUMB_PX`` px): the tone-mapped panorama of an HDRI, the rendered swatch of a texture."""
    item = skies().get(asset_id) or grounds().get(asset_id)
    if item is None:
        return None
    p = CACHE / "thumbs" / f"{asset_id}.png"
    if not p.exists():
        if item["kind"] == "hdris":
            url = f"{CDN}/asset_img/primary/{asset_id}.png?height={THUMB_PX}"
        else:
            url = f"{CDN}/asset_img/thumbs/{asset_id}.png?width={THUMB_PX}&height={THUMB_PX}&format=png"
        _download(url, p)
    return p


# ------------------------------------------------------------------ the assets
def _files(asset_id: str) -> dict:
    return json.loads(_get(f"{API}/files/{urllib.parse.quote(asset_id)}"))


def fetch_sky(asset_id: str) -> Path:
    """The HDRI at ``HDRI_RES``, or at 2k when Poly Haven has none of that size (``asset/polyhaven/hdris/<id>_4k.hdr``
    either way), downloaded once."""
    if asset_id not in skies():
        raise KeyError(f"unknown sky {asset_id!r}")
    p = CACHE / "hdris" / f"{asset_id}_{HDRI_RES}.hdr"
    if not p.exists():
        f = _files(asset_id)
        res = f.get("hdri", {}).get(HDRI_RES) or f.get("hdri", {}).get("2k") or {}
        if "hdr" not in res:
            raise RuntimeError(f"Poly Haven has no {HDRI_RES} .hdr of {asset_id}")
        log.info("Poly Haven: downloading %s (%.0f MB)", asset_id, res["hdr"].get("size", 0) / 1e6)
        _download(res["hdr"]["url"], p)
    return p


def fetch_ground(asset_id: str) -> dict:
    """A texture's albedo and normal at ``TEXTURE_RES`` (``asset/polyhaven/textures/<id>/``), downloaded once. They are returned
    as a layer-material record: ``files`` (albedo, normal), ``tile_m`` (the texture's real size), ``specular`` (a little gloss
    for snow, ice and wet ground, none for the rest), ``source``."""
    item = grounds().get(asset_id)
    if item is None:
        raise KeyError(f"unknown ground {asset_id!r}")
    d = CACHE / "textures" / asset_id
    paths = {"albedo": d / f"{asset_id}_diff_{TEXTURE_RES}.jpg", "normal": d / f"{asset_id}_nor_gl_{TEXTURE_RES}.jpg"}
    if not all(p.exists() for p in paths.values()):
        f = _files(asset_id)
        for key, names in (("albedo", ("Diffuse", "diff", "Albedo", "albedo")), ("normal", ("nor_gl", "Normal", "normal"))):
            entry = next((f[n].get(TEXTURE_RES, {}).get("jpg") for n in names if n in f and f[n].get(TEXTURE_RES, {}).get("jpg")), None)
            if entry is None:
                raise RuntimeError(f"Poly Haven has no {TEXTURE_RES} {key} map of {asset_id}")
            _download(entry["url"], paths[key])
    words = " ".join([*item["tags"], *item["categories"], item["name"]]).lower()
    glossy = any(w in words for w in ("snow", "ice", "wet", "mud", "puddle"))
    return {"files": {k: str(p.resolve()) for k, p in paths.items()}, "tile_m": float(item["tile_m"]), "roughness_mean": 0.6 if glossy else 0.85,
            "specular": 0.15 if glossy else 0.0, "source": f"polyhaven:{asset_id}", "name": item["name"], "url": item["url"]}


def sun_from_hdri(asset_id: str) -> dict | None:
    """The direction of the HDRI's sun (azimuth from +x towards +y, elevation above the horizon) and how much it stands out
    from the sky. None when nothing in the map is far brighter than the rest (overcast, night)."""
    return sun_in_map(str(fetch_sky(asset_id)))


def sun_in_map(path: str) -> dict | None:
    """``sun_from_hdri`` on a lat-long HDR file."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    small = cv2.resize(img, (512, 256), interpolation=cv2.INTER_AREA)
    lum = small @ np.array([0.0722, 0.7152, 0.2126], np.float32)        # BGR
    v, u = np.unravel_index(int(np.argmax(lum)), lum.shape)
    ratio = float(lum[v, u] / max(float(np.median(lum)), 1e-6))
    if ratio < 1000.0:            # A real sun is tens of thousands of times the sky. A bright patch of cloud is not.
        return None
    az = (0.5 - u / lum.shape[1]) * 360.0           # The texture's centre column faces +x. Columns run against the azimuth.
    el = 90.0 - 180.0 * v / lum.shape[0]
    return {"azimuth_deg": round(float(az % 360.0), 1), "elevation_deg": round(float(max(el, 2.0)), 1), "ratio": round(ratio, 1), "source": "hdri"}

