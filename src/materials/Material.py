from abc import ABC, abstractmethod
from HitInfo import HitInfo

from TypeAliases import Colour, normalize
import numpy as np


class Material(ABC):
    """
    ABC for rendering materials.
    """

    @abstractmethod
    def get_color(self, hit: HitInfo) -> Colour:
        """
        Get the color of the material at the hit point.

        Args:
            hit (HitInfo): Hit information of the ray.

        Returns:
            tuple[float, float, float]: RGB color of the material at the hit point.
        """
        pass


class SolidColorMaterial(Material):
    """
    Material that has a solid color, and no shading.
    """

    def __init__(self, colour: Colour):
        self.colour = colour

    def get_color(self, hit: HitInfo) -> Colour:
        return self.colour


class PartiallyReflectiveMaterial(Material):
    """
    Material that is partially reflective.
    """

    def __init__(self, colour: Colour, reflectivity: float):
        self.colour = colour
        self.reflectivity = reflectivity

    def get_color(self, hit: HitInfo) -> Colour:
        # the reflection direction is the opposite of the ray direction wrt the hit normal
        hit_direction = normalize(np.array(hit.hit_direction, dtype=np.float64))
        hit_normal = normalize(np.array(hit.normal, dtype=np.float64))
        reflection_direction = (
            hit_direction - 2 * np.dot(hit_direction, hit_normal) * hit_normal
        )
        reflection = hit.scene.trace_ray(
            ray_origin=(
                np.array(hit.world_position, dtype=np.float64)
                + hit.scene.min_distance * hit_normal
            ),
            ray_direction=reflection_direction,
            depth=hit.ray_depth + 1,
        )
        if reflection is not None:
            return tuple(
                np.array(self.colour, dtype=np.float64) * (1 - self.reflectivity)
                + np.array(
                    reflection.object.material.get_color(reflection), dtype=np.float64
                )
                * self.reflectivity
            )
        return self.colour
