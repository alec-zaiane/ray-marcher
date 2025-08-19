from sdfs.SignedDistanceField import SignedDistanceField
import numpy as np

from TypeAliases import WorldCoordinates


class Sphere(SignedDistanceField):
    def __init__(
        self,
        radius: float,
        position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        """
        Initialize a sphere signed distance field.

        Args:
            radius (float): Radius of the sphere.
            position_offset (tuple[float, float, float]): Offset to apply to the sphere's position.
        """
        super().__init__(np.array(position_offset, dtype=float))
        self.radius = radius

    def _signed_distance(self, position: WorldCoordinates) -> float:
        return float(np.linalg.norm(position) - self.radius)
