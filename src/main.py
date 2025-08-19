from RenderableObject import RenderableObject
from sdfs import Sphere
from Camera import Camera
from Scene import Scene
from functools import partial
from materials.Material import SolidColorMaterial, PartiallyReflectiveMaterial

import numpy as np


def main():
    scene = Scene(
        camera=Camera(
            position=np.array([0.0, 0.0, 4.10]),
            direction=(0.0, 0.0, -1.0),
            up=(0.0, 1.0, 0.0),
            focal_length=2.0,
            width_pixels=200,
            height_pixels=300,
            rays_per_pixel=1,
        ),
        objects=[
            RenderableObject(
                sdf=partial(Sphere, radius=1.0),
                material=PartiallyReflectiveMaterial(
                    colour=(1.0, 0.0, 0.0), reflectivity=0.5
                ),
                position=(0.0, 0.0, -1.0),
            ),
            RenderableObject(
                sdf=partial(Sphere, radius=0.5),
                material=PartiallyReflectiveMaterial(
                    colour=(0.0, 1.0, 0.0), reflectivity=0.5
                ),
                position=(0.75, 0.0, 0.0),
            ),
        ],
        background_color=(0.0, 0.0, 0.0),
        max_steps=100,
        min_distance=0.001,
    )

    image = scene.render(parallel=True)
    image.show()


if __name__ == "__main__":
    main()
