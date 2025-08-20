from dataclasses import dataclass
from typing import TYPE_CHECKING

from TypeAliases import WorldCoordinates, WorldDirection

if TYPE_CHECKING:
    from Scene import Scene
    from RenderableObject import RenderableObject


@dataclass
class HitInfo:
    scene: "Scene"
    hit_direction: WorldDirection
    world_position: WorldCoordinates
    normal: WorldDirection
    object: "RenderableObject"
    steps_taken: int
    ray_depth: int
