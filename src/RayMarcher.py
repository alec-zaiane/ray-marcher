from numba import njit, prange  # type: ignore[import-untyped]

import numpy as np
import numpy.typing as npt
from SignedDistanceField import dispatch_sdf, get_normal


@njit(parallel=True, fastmath=True)  # type: ignore[no-untyped-def]
def march_rays_numba(
    ray_origins: npt.NDArray[np.float64],
    ray_directions: npt.NDArray[np.float64],
    sdf_types: npt.NDArray[np.int64],
    sdf_configurations: npt.NDArray[np.float64],
    max_steps: int,
    min_distance: float,
    stop_if_over_distance: float = 1e6,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """
    March all rays until they hit an object or exceed the maximum number of steps.

    Args:
        ray_origins (npt.NDArray[np.float64]): Origins of the rays in world coordinates. (shape: (N, 3))
        ray_directions (npt.NDArray[np.float64]): Directions of the rays in world coordinates. (shape: (N, 3))
        sdf_types (npt.NDArray[np.int64]): Types of the signed distance fields for each ray. (shape: (N,))
        sdf_configurations (npt.NDArray[np.float64]): Configuration parameters for the SDFs. (shape: (N, M))
        max_steps (int): Maximum number of steps to march each ray.
        min_distance (float): Minimum distance to consider a hit.
        stop_if_over_distance (float, optional): If a ray exceeds this distance from the scene, it will be assumed to have missed all objects.
    Returns:
        npt.NDArray[np.float64]: Final positions of the rays after marching and normals of hit surface. (shape: (N, 6)) Rays that do not hit any object will return [inf, inf, inf, inf, inf, inf].
        npt.NDArray[np.int64]: Auxiliary data: (number of steps for each array, index of hit object (or -1 if no hit): Shape: (N, 2))
    """
    num_rays = ray_origins.shape[0]
    final_positions_and_normals = np.full((num_rays, 6), np.inf, dtype=np.float64)
    auxiliary_data = np.full((num_rays, 2), -1, dtype=np.int64)

    for i in prange(num_rays):
        auxiliary_data[i, 0] = 0  # Initialize steps taken to 0
        ray_origin = ray_origins[i]
        ray_direction = ray_directions[i]

        position = ray_origin.astype(np.float64)
        for _ in range(max_steps):
            closest_sdf_distance = np.inf
            closest_sdf_index = -1
            for j in range(sdf_types.shape[0]):
                sdf_type = sdf_types[j]
                sdf_configuration = sdf_configurations[j]
                distance = dispatch_sdf(position, sdf_type, sdf_configuration)
                if distance < closest_sdf_distance:
                    closest_sdf_distance = distance
                    closest_sdf_index = j

            if closest_sdf_distance < min_distance:
                final_positions_and_normals[i, :3] = position
                final_positions_and_normals[i, 3:] = get_normal(
                    position,
                    sdf_types[closest_sdf_index],
                    sdf_configurations[closest_sdf_index],
                )
                auxiliary_data[i, 1] = closest_sdf_index
                break
            if closest_sdf_distance > stop_if_over_distance:
                # If the ray is too far from the scene, assume it missed all objects
                final_positions_and_normals[i, :3] = np.inf
                final_positions_and_normals[i, 3:] = np.inf
                auxiliary_data[i, 1] = -1
                break
            position += ray_direction * closest_sdf_distance
            auxiliary_data[i, 0] += 1
    return final_positions_and_normals, auxiliary_data
