"""The crop registry: how a crop appears in the scene graph and what its trellis looks like."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Crop:
    name: str
    object_type: str                  # ``SceneObject.type``
    semantic_class: str               # USD semantic label
    post_height_m: float = 0.0
    post_diameter_m: float = 0.0


CROPS: dict[str, Crop] = {}
DEFAULT_CROP = "apple"


def _register(crop: Crop) -> Crop:
    CROPS[crop.name] = crop
    return crop


# Tall-spindle apple block: 2.45 m posts, 14 cm thick.
_register(Crop(name="apple", object_type="apple_tree", semantic_class="tree", post_height_m=2.45, post_diameter_m=0.14))


def get(name: str | None) -> Crop:
    """The crop by name, or the default when unknown."""
    if not name:
        return CROPS[DEFAULT_CROP]
    return CROPS.get(str(name).strip().lower(), CROPS[DEFAULT_CROP])


def plant_types() -> tuple:
    return tuple(sorted({c.object_type for c in CROPS.values()}))


def is_plant(object_type: str) -> bool:
    return object_type in plant_types()
