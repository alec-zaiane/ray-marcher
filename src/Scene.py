from dataclasses import dataclass

from RenderableObject import RenderableObject
from Camera import Camera
from HitInfo import HitInfo
from TypeAliases import WorldDirection, WorldCoordinates, Colour

import numpy as np
import PIL.Image as Image

from tqdm import tqdm

from typing import Optional

from concurrent.futures import ThreadPoolExecutor, as_completed
import os


@dataclass
class Scene:
    objects: list[RenderableObject]
    camera: Camera
    background_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_steps: int = 100
    min_distance: float = 1e-6

    def _get_closest_object(
        self, position: WorldCoordinates
    ) -> Optional[tuple[RenderableObject, float]]:
        """
        Find the closest object to the given position in the scene, as well as the distance to that object.

        Args:
            position (WorldCoordinates): The position in world coordinates to check against the objects.
        Returns:
            tuple[RenderableObject, float]: The closest object and its distance to the position, or None if no object is found.
        """
        closest_object = None
        closest_distance = float("inf")

        for obj in self.objects:
            distance = obj.sdf.get_distance(position)
            if distance < closest_distance:
                closest_distance = distance
                closest_object = obj
        if closest_object is not None:
            return closest_object, closest_distance
        return None

    def trace_ray(
        self,
        ray_origin: WorldCoordinates,
        ray_direction: WorldDirection,
    ) -> Optional[HitInfo]:
        """
        Trace a ray through the scene and return the hit information if it intersects any object.

        Args:
            ray_origin (WorldCoordinates): The origin of the ray in world coordinates.
            ray_direction (WorldDirection): The direction of the ray in world coordinates.
        Returns:
            HitInfo: Information about the hit, or None if no hit occurs.
        """
        direction_ndarray = np.array(ray_direction, dtype=np.float64)
        current_position = np.array(ray_origin, dtype=np.float64)
        for step_count in range(self.max_steps):
            closest_object_info = self._get_closest_object(tuple(current_position))
            if closest_object_info is None:
                return None
            closest_object, distance = closest_object_info
            if distance < self.min_distance:
                return HitInfo(
                    scene=self,
                    hit_direction=ray_direction,
                    world_position=tuple(current_position),
                    normal=closest_object.sdf.get_normal(tuple(current_position)),
                    object=closest_object,
                    steps_taken=step_count,
                )
            current_position += direction_ndarray * distance
        return None

    def render(self, parallel: bool = True) -> Image.Image:
        all_rays = self.camera.generate_rays()
        image_data = np.zeros(
            (self.camera.height_pixels, self.camera.width_pixels, 3), dtype=np.float32
        )

        def _process_pixel(item: tuple[tuple[int, int], list[WorldDirection]]):
            pixel_coordinate, sample_rays = item
            returned_colours: list[Colour] = []
            for ray in sample_rays:
                hit_info = self.trace_ray(self.camera.position, ray)
                returned_colours.append(
                    hit_info.object.material.get_color(hit_info)
                    if hit_info is not None
                    else self.background_color
                )
            average_color = np.mean(returned_colours, axis=0)
            return pixel_coordinate, average_color

        if parallel:
            max_workers = os.cpu_count() or 1
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_process_pixel, item) for item in all_rays.items()
                ]
                for future in tqdm(
                    as_completed(futures),
                    desc="Processing pixels...",
                    total=len(futures),
                    unit="pixel",
                ):
                    pixel_coordinate, average_color = future.result()
                    image_data[pixel_coordinate[1], pixel_coordinate[0]] = average_color
        else:
            for pixel_coordinate, sample_rays in tqdm(
                all_rays.items(),
                desc="Processing pixels...",
                total=len(all_rays),
                unit="pixel",
            ):
                average_color = _process_pixel((pixel_coordinate, sample_rays))[1]
                image_data[pixel_coordinate[1], pixel_coordinate[0]] = average_color

        # normalize the image data to [0, 255] range
        image_data = np.clip(image_data * 255, 0, 255).astype(np.uint8)
        image = Image.fromarray(image_data, mode="RGB")
        return image
