from sdfs.SignedDistanceField import SignedDistanceField
import numpy as np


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
        super().__init__(position_offset)
        self.radius = radius

    def _signed_distance(self, position: tuple[float, float, float]) -> float:
        return float(np.linalg.norm(np.array(position)) - self.radius)
