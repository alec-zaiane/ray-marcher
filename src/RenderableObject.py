from materials.Material import Material
from sdfs.SignedDistanceField import SignedDistanceField
from functools import partial


class RenderableObject:
    def __init__(
        self,
        material: Material,
        position: tuple[float, float, float],
        sdf: partial[SignedDistanceField],
    ):
        self.material = material
        self.position = position
        self.sdf = sdf(position_offset=position)
