from RenderableObject import RenderableObject
from Camera import Camera
from Scene import Scene
from materials.Material import PartiallyReflectiveMaterial
from materials.Textures import SolidColorTexture, CheckerboardTexture
from materials.LightShadedMaterial import Light, LightShadedMaterial
from SignedDistanceField import SPHERE, CUBE
import numpy as np


def main():
    ambient_light = Light(
        colour=(0.1, 0.1, 0.1),
        direction=None,
        intensity=0.5,
    )
    sun_light = Light(
        colour=(1.0, 1.0, 1.0),
        direction=np.array([0.0, 0.0, 1.0]),
        intensity=0.5,
    )

    scene = Scene(
        camera=Camera(
            position=np.array([0.0, -10, 4]),
            direction=(0, 0.99503719, -0.32950372),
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
                    texture=CheckerboardTexture(
                        colour1=(0.5, 0.5, 0.5),
                        colour2=(0.2, 0.2, 0.2),
                        scale=0.25,
                    ),
                    reflectivity=0.5,
                ),
            ),
            RenderableObject(
                sdf_type=SPHERE,
                sdf_configuration=np.array([0, 0, 0.5, 0.75], dtype=np.float64),
                material=LightShadedMaterial(
                    lights=[ambient_light, sun_light],
                    albedo_texture=SolidColorTexture((0.0, 1.0, 0.0)),
                ),
            ),
            RenderableObject(
                sdf_type=SPHERE,
                sdf_configuration=np.array([1.1, 2, 0.75, 0.75], dtype=np.float64),
                material=PartiallyReflectiveMaterial(
                    texture=SolidColorTexture((1.0, 0.0, 0.0)),
                    reflectivity=0.95,
                ),
            ),
            RenderableObject(
                sdf_type=SPHERE,
                sdf_configuration=np.array([-1.1, 2, 0.75, 0.75], dtype=np.float64),
                material=PartiallyReflectiveMaterial(
                    texture=SolidColorTexture((0.0, 0.0, 1.0)),
                    reflectivity=0.95,
                ),
            ),
        ],
        background_color=(0.2, 0.2, 0.2),
        max_steps=300,
        max_depth=30,
        min_distance=0.01,
        max_distance=10,
    )

    image = scene.render()
    image.save("output.png")
    image.show()


if __name__ == "__main__":
    main()
