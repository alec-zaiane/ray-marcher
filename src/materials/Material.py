from abc import ABC, abstractmethod
from HitInfo import HitInfo

from TypeAliases import Colour, normalize
import numpy as np
from materials.Textures import Texture, get_color_from_texture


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


class AlbedoOnlyMaterial(Material):
    """
    Material that has a solid color, and no shading.
    """

    def __init__(self, texture: Texture):
        self.texture = texture

    def get_color(self, hit: HitInfo) -> Colour:
        return get_color_from_texture(self.texture, hit.world_position, hit.normal)


class PartiallyReflectiveMaterial(Material):
    """
    Material that is partially reflective.
    """

    def __init__(self, texture: Texture, reflectivity: float):
        self.texture = texture
        self.reflectivity = reflectivity

    def get_color(self, hit: HitInfo) -> Colour:
        base_colour = get_color_from_texture(
            self.texture, hit.world_position, hit.normal
        )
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
        reflection_colour = (
            reflection.object.material.get_color(reflection)
            if reflection
            else hit.scene.background_color
        )

        return tuple(
            np.array(base_colour, dtype=np.float64) * (1 - self.reflectivity)
            + np.array(reflection_colour, dtype=np.float64) * self.reflectivity
        )
