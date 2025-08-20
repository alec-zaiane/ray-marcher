from materials.Material import Material
import numpy.typing as npt
import numpy as np


class RenderableObject:
    def __init__(
        self,
        material: Material,
        sdf_type: int,
        sdf_configuration: npt.NDArray[np.float64],
    ):
        self.material = material
        self.sdf_type = sdf_type
        self.sdf_configuration = sdf_configuration
