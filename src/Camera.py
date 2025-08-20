from dataclasses import dataclass
import numpy as np
from TypeAliases import (
    Homogeneous4x4,
    ScreenCoordinates,
    RasterCoordinates,
    WorldDirection,
    WorldCoordinates,
    normalize,
)

from tqdm import tqdm


@dataclass
class Camera:
    position: WorldCoordinates
    direction: tuple[float, float, float]
    up: tuple[float, float, float]
    focal_length: float

    width_pixels: int
    height_pixels: int

    rays_per_pixel: int

    # Raster space: pixels
    # screen space: [-1, 1] x, [-1, 1] y

    def __post_init__(self):
        self.direction = tuple(normalize(np.array(self.direction, dtype=float)))
        self.up = tuple(normalize(np.array(self.up, dtype=float)))

    def get_homogeneous_transform(self) -> Homogeneous4x4:
        """
        Get the homogeneous transformation matrix for the camera.

        Returns:
            np.ndarray: 4x4 transformation matrix.
        """
        forward = normalize(np.array(self.direction, dtype=float))
        up_raw = np.array(self.up, dtype=float)
        up_proj = up_raw - np.dot(up_raw, forward) * forward
        up_vec = normalize(up_proj)
        right = normalize(np.cross(forward, up_vec))
        up_vec = np.cross(right, forward)
        transform = np.eye(4)
        transform[:3, :3] = np.column_stack((right, up_vec, -forward))
        transform[:3, 3] = np.array(self.position, dtype=float)
        return transform

    def _screen_to_raster(self, coords: ScreenCoordinates) -> RasterCoordinates:
        """
        Convert screen coordinates to raster pixel coordinates.

        Args:
            x (float): X coordinate in screen space [-1, 1].
            y (float): Y coordinate in screen space [-1, 1].

        Returns:
            tuple[int, int]: Pixel coordinates (x, y).
        """
        pixel_x = int((coords[0] + 1) * 0.5 * self.width_pixels)
        pixel_y = int((coords[1] + 1) * 0.5 * self.height_pixels)
        return np.array([pixel_x, pixel_y], dtype=np.int64)

    def _raster_to_screen(self, coords: RasterCoordinates) -> ScreenCoordinates:
        """
        Convert raster pixel coordinates to screen coordinates.

        Args:
            x (int): X coordinate in raster space.
            y (int): Y coordinate in raster space.

        Returns:
            tuple[float, float]: Screen coordinates (x, y) in range [-1, 1].
        """
        screen_x = (coords[0] / self.width_pixels) * 2 - 1
        screen_y = (coords[1] / self.height_pixels) * 2 - 1
        return np.array([screen_x, screen_y], dtype=np.float64)

    def generate_rays(self) -> dict[tuple[int, int], list[WorldDirection]]:
        """
        Generate rays originating from the camera position, directed towards the scene.

        NDarray will be of shape (rays_per_pixel, 3) where each row is a ray direction vector.
        Trace rays from the camera position along these directions to sample the scene.

        Args:
            rays_per_pixel (int, optional): Number of rays per pixel (samples). Defaults to 1.

        Returns:
            list[dict[tuple[int,int], HomogeneousVector]]: List of dictionaries mapping pixel coordinates to rays
        """
        aspect_ratio = self.width_pixels / self.height_pixels
        camera_transform = self.get_homogeneous_transform()
        R = camera_transform[:3, :3]

        rays: dict[tuple[int, int], list[WorldDirection]] = {}
        for pixel_x in tqdm(range(self.width_pixels), desc="Generating rays"):
            for pixel_y in range(self.height_pixels):
                if (pixel_x, pixel_y) not in rays:
                    rays[(pixel_x, pixel_y)] = []
                # focal plane is at z = -focal_length_mm
                samples = self.rays_per_pixel if self.rays_per_pixel > 0 else 1
                for _ in range(samples):
                    jitter_x = (
                        np.random.uniform(-0.5, 0.5) if self.rays_per_pixel > 1 else 0.0
                    )
                    jitter_y = (
                        np.random.uniform(-0.5, 0.5) if self.rays_per_pixel > 1 else 0.0
                    )
                    screen_x = ((pixel_x + 0.5 + jitter_x) / self.width_pixels) * 2 - 1
                    screen_y = ((pixel_y + 0.5 + jitter_y) / self.height_pixels) * 2 - 1

                    local_direction = normalize(
                        np.array(
                            [
                                screen_x * aspect_ratio,
                                screen_y,
                                -self.focal_length,
                            ],
                            dtype=float,
                        )
                    )
                    world_direction = normalize(R @ local_direction)
                    rays[(pixel_x, pixel_y)].append(world_direction)
        return rays
