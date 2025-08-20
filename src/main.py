from RenderableObject import RenderableObject
from Camera import Camera
from Scene import Scene
from materials.Material import PartiallyReflectiveMaterial, SolidColorMaterial
from materials.LightShadedMaterial import Light, LightShadedMaterial
from SignedDistanceField import SPHERE, CUBE
import numpy as np


def main():
    ambient_light = Light(
        colour=(0.1, 0.1, 0.1),
        direction=None,
        intensity=0.1,
    )
    sun_light = Light(
        colour=(1.0, 1.0, 1.0),
        direction=np.array([0.0, 0.0, 1.0]),
        intensity=1.0,
    )

    scene = Scene(
        camera=Camera(
            position=np.array([0.0, -10, 1]),
            direction=(0, 0.99503719, -0.09950372),
            up=(0.0, 0.0, -1.0),
            focal_length=4.5,
            width_pixels=int(1280),
            height_pixels=int(720),
            rays_per_pixel=1,
        ),
        objects=[
            RenderableObject(  # floor
                sdf_type=CUBE,
                sdf_configuration=np.array([0, 0, -100.25, 100], dtype=np.float64),
                material=PartiallyReflectiveMaterial(
                    colour=(1.0, 0.0, 0.0), reflectivity=0.5
                ),
            ),
            RenderableObject(
                sdf_type=SPHERE,
                sdf_configuration=np.array([0, 0, 0.5, 0.75], dtype=np.float64),
                material=LightShadedMaterial(
                    lights=[ambient_light, sun_light],
                    albedo=(0.5, 0.5, 0.5),
                ),
            ),
        ],
        background_color=(0.0, 0.0, 0.0),
        max_steps=200,
        min_distance=0.01,
    )

    image = scene.render()
    image.show()


if __name__ == "__main__":
    main()
