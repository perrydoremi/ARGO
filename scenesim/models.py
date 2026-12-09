"""The scene graph: a JSON file of placed objects the USD stage is built from. Metres, Z up, degrees."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Point3D:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class Dimensions:
    width: float = 1.0
    length: float = 1.0
    height: float = 1.0


@dataclass
class SceneObject:
    """One placed asset: a plant (``variant`` names its mesh directory, ``rotation_z`` its yaw), a ``pole`` at
    ``position``, or a ``wire`` (a unit cylinder scaled by ``scale`` = [radius, radius, length] along +X)."""

    id: str
    type: str
    position: Point3D
    rotation_z: float = 0.0
    dimensions: Dimensions = field(default_factory=Dimensions)
    variant: str = ""
    scale: Optional[list] = None
    row: Optional[int] = None
    description: str = ""


@dataclass
class OrchardScene:
    id: str
    description: str = ""
    style: str = ""
    field_size: list = field(default_factory=lambda: [50.0, 50.0])
    env_assets: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def scene_to_dict(scene: OrchardScene) -> dict:
    return asdict(scene)

