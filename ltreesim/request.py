"""The request file: JSON with ``//`` comments. ``trees.jsonc`` in this package is the base that lists every setting with its default and a one-line description. ``load()`` layers a request over it, so a request only needs the fields that differ."""

from __future__ import annotations

import json
import re
from pathlib import Path

BASE_FILE = "trees.jsonc"


def project_root() -> Path:
    """The repository: the parent of this package."""
    return Path(__file__).resolve().parents[1]


def base_path() -> Path:
    """``trees.jsonc`` beside this module."""
    return Path(__file__).resolve().parent / BASE_FILE


def parse(text: str, source="request") -> dict:
    """A request from JSON text with ``//`` line comments. It must be an object."""
    try:
        req = json.loads(re.sub(r"(^|\s)//.*", "", text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source} is not valid JSON: {exc}") from None
    if not isinstance(req, dict):
        raise ValueError(f"{source} must contain a JSON object")
    return req


def read(path) -> dict:
    """Parse the request file at ``path``."""
    return parse(Path(path).read_text(), path)


def merged(base: dict, over: dict) -> dict:
    """``over`` on top of ``base``. Objects merge key by key and anything else replaces."""
    out = dict(base)
    for key, value in over.items():
        out[key] = merged(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def base() -> dict:
    """The parsed base file."""
    path = base_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; restore it with: git checkout {path.parent.name}/{BASE_FILE}")
    return read(path)


def layer(over: dict) -> dict:
    """``over`` on top of the base file: every block starts from ``trees.jsonc`` and the fields ``over`` lists replace it key by key. ``"articulated": true/false`` is shorthand for ``{"enabled": ...}``."""
    over = dict(over)
    if isinstance(over.get("articulated"), bool):
        over["articulated"] = {"enabled": over["articulated"]}
    return merged(base(), over)


def load(path) -> dict:
    """The request file at ``path`` layered over the base file."""
    return layer(read(path))
