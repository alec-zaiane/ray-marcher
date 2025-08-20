import numpy as np
import numpy.typing as npt

from TypeAliases import WorldCoordinates, WorldDirection, normalize
from numba import njit  # type: ignore[import-untyped]


# SDF types
# Originally this was class-based, but that didn't work with numba.
SPHERE = 0
CUBE = 1


@njit
def _sphere_sdf(
    query_position: WorldCoordinates, configuration: npt.NDArray[np.float64]
) -> float:
    # configuration: [x, y, z, radius]
    offset = configuration[:3]
    radius = configuration[3]
    return np.linalg.norm(query_position - offset) - radius


@njit
def _cube_sdf(
    query_position: WorldCoordinates, configuration: npt.NDArray[np.float64]
) -> float:
    # configuration: [x, y, z, size]
    offset = configuration[:3]
    size = configuration[3]
    half_size = size / 2.0
    d = np.abs(query_position - offset) - size
    return np.linalg.norm(np.maximum(d, 0.0)) + min(max(d[0], max(d[1], d[2])), 0.0)


@njit
def dispatch_sdf(
    query_position: WorldCoordinates,
    sdf_type: int,
    configuration: npt.NDArray[np.float64],
):
    if sdf_type == SPHERE:
        return _sphere_sdf(query_position, configuration)
    elif sdf_type == CUBE:
        return _cube_sdf(query_position, configuration)
    else:
        raise ValueError(f"Unknown SDF type: {sdf_type}")


@njit
def get_normal(
    query_position: WorldCoordinates,
    sdf_type: int,
    configuration: npt.NDArray[np.float64],
    eps: float = 1e-4,
) -> WorldDirection:
    """
    Compute the normal vector at a given position in the signed distance field.

    Args:
        query_position (WorldCoordinates): The position to compute the normal for.
        sdf_type (int): The type of the signed distance field.
        configuration (npt.NDArray[np.float64]): Configuration parameters for the SDF.
        eps (float): Small value to compute the gradient.

    Returns:
        WorldDirection: The normal vector at the given position.
    """

    def f(query_position: WorldCoordinates) -> float:
        return dispatch_sdf(query_position, sdf_type, configuration)

    dx = f(query_position + np.array([eps, 0.0, 0.0])) - f(
        query_position - np.array([eps, 0.0, 0.0])
    )
    dy = f(query_position + np.array([0.0, eps, 0.0])) - f(
        query_position - np.array([0.0, eps, 0.0])
    )
    dz = f(query_position + np.array([0.0, 0.0, eps])) - f(
        query_position - np.array([0.0, 0.0, eps])
    )

    return normalize(np.array([dx, dy, dz], dtype=np.float64))
