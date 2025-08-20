import numpy as np
import numpy.typing as npt

from typing import TypeAlias, Any
from numba import njit  # type: ignore[import-untyped]

Homogeneous4x4: TypeAlias = npt.NDArray[np.float64]
HomogeneousVector: TypeAlias = npt.NDArray[np.float64]
ScreenCoordinates: TypeAlias = npt.NDArray[np.float64]
RasterCoordinates: TypeAlias = npt.NDArray[np.int64]
WorldCoordinates: TypeAlias = npt.NDArray[np.float64]
WorldDirection: TypeAlias = npt.NDArray[np.float64]
Colour: TypeAlias = tuple[float, float, float]


# not really anywhere good to put this
@njit
def normalize(v: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    norm = np.linalg.norm(v)
    return v if norm == 0 else v / norm
