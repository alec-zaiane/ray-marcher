from materials.Material import Material
from TypeAliases import Colour, WorldDirection, normalize
from dataclasses import dataclass
from typing import Optional
from HitInfo import HitInfo
import numpy as np
from materials.Textures import Texture, get_color_from_texture


@dataclass
class Light:
    colour: Colour
    direction: Optional[WorldDirection] = None
    """A light with no direction is ambient light."""
    intensity: float = 1.0


class LightShadedMaterial(Material):
    def __init__(self, lights: list[Light], albedo_texture: Texture):
        super().__init__()
        self.lights = lights
        self.albedo = albedo_texture

    def get_color(self, hit: HitInfo) -> Colour:
        color = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        for light in self.lights:
            if light.direction is None:
                color += np.array(light.colour) * light.intensity
            else:
                light_dir = normalize(np.array(light.direction))
                dot = np.dot(hit.normal, light_dir)
                if dot > 0:
                    color += np.array(light.colour) * light.intensity * dot
        color *= np.array(
            get_color_from_texture(self.albedo, hit.world_position, hit.normal),
            dtype=np.float64,
        )
        return tuple(color)
