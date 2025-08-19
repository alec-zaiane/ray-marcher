import numpy as np
import numpy.typing as npt

from typing import TypeAlias

Homogeneous4x4: TypeAlias = npt.NDArray[np.float64]
HomogeneousVector: TypeAlias = npt.NDArray[np.float64]
ScreenCoordinates: TypeAlias = npt.NDArray[np.float64]
RasterCoordinates: TypeAlias = npt.NDArray[np.int64]
WorldCoordinates: TypeAlias = npt.NDArray[np.float64]
WorldDirection: TypeAlias = npt.NDArray[np.float64]
Colour: TypeAlias = tuple[float, float, float]


# not really anywhere good to put this
def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    return v if norm == 0 else v / norm
