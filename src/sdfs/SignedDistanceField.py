from abc import ABC, abstractmethod

import numpy as np

from TypeAliases import WorldCoordinates, WorldDirection, normalize


class SignedDistanceField(ABC):
    """
    Abstract base class for signed distance fields.
    """

    def __init__(self, position_offset: WorldCoordinates = (0.0, 0.0, 0.0)):
        """
        Initialize the signed distance field with an optional position offset.

        Args:
            position_offset (tuple[float, float, float]): Offset to apply to the position.
        """
        self.position_offset = position_offset

    def get_distance(self, position: WorldCoordinates) -> float:
        corrected_position = (
            position[0] - self.position_offset[0],
            position[1] - self.position_offset[1],
            position[2] - self.position_offset[2],
        )
        return self._signed_distance(corrected_position)

    @abstractmethod
    def _signed_distance(self, position: WorldCoordinates) -> float:
        """
        Abstract method to compute the signed distance from the field to a point.

        Ignores the self.position_offset.

        Args:
            position (tuple[float, float, float]): The position to compute the signed distance for.
        Returns:
            float: The signed distance from the field to the point.
        """
        pass

    def get_normal(self, position: WorldCoordinates) -> WorldDirection:
        """
        Compute the normal vector at a given position in the signed distance field.

        (The opposite of the gradient of the SDF.)
        """
        # from https://iquilezles.org/articles/normalsSDF/
        eps = 1e-4
        f = self.get_distance
        p = np.array(position, dtype=float)
        dx = f(tuple(p + np.array([eps, 0.0, 0.0]))) - f(
            tuple(p - np.array([eps, 0.0, 0.0]))
        )
        dy = f(tuple(p + np.array([0.0, eps, 0.0]))) - f(
            tuple(p - np.array([0.0, eps, 0.0]))
        )
        dz = f(tuple(p + np.array([0.0, 0.0, eps]))) - f(
            tuple(p - np.array([0.0, 0.0, eps]))
        )
        return tuple(normalize(np.array([dx, dy, dz], dtype=float)))
