"""Textures take in a world position and normal, and return a color."""

from TypeAliases import Colour, WorldCoordinates, WorldDirection
from typing import Protocol

# File structure is a bit strange since this was intended to be @njit compiled, but the classes didn't like it.


class Texture(Protocol):
    """A texture that can return a color based on world position and normal."""

    def get_color(self, position: WorldCoordinates, normal: WorldDirection) -> Colour:
        """Get the color from the texture at the given position and normal."""
        raise NotImplementedError()


def get_color_from_texture(
    texture: Texture, position: WorldCoordinates, normal: WorldDirection
) -> Colour:
    """Get the color from a texture at a given world position and normal."""
    return texture.get_color(position, normal)


class SolidColorTexture:
    """A texture that returns a solid color."""

    def __init__(self, colour: Colour):
        self.colour = colour

    def get_color(self, position: WorldCoordinates, normal: WorldDirection) -> Colour:
        """Return the solid color."""
        return self.colour


class CheckerboardTexture:
    def __init__(self, colour1: Colour, colour2: Colour, scale: float = 1.0):
        self.colour1 = colour1
        self.colour2 = colour2
        self.scale = scale

    def get_color(self, position: WorldCoordinates, normal: WorldDirection) -> Colour:
        x = int(position[0] * self.scale)
        y = int(position[1] * self.scale)
        z = int(position[2] * self.scale)

        if (x + y + z) % 2 == 0:
            return self.colour1
        else:
            return self.colour2
