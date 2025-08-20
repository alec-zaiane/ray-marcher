from materials.Material import Material
from TypeAliases import Colour, WorldDirection, normalize
from dataclasses import dataclass
from typing import Optional
from HitInfo import HitInfo
import numpy as np


@dataclass
class Light:
    colour: Colour
    direction: Optional[WorldDirection] = None
    """A light with no direction is ambient light."""
    intensity: float = 1.0


class LightShadedMaterial(Material):
    def __init__(self, lights: list[Light], albedo: Colour = (1.0, 1.0, 1.0)):
        super().__init__()
        self.lights = lights
        self.albedo = albedo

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
        color *= np.array(self.albedo)
        return tuple(color)
