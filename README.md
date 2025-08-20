# Ray-Marcher

![Example output](src/output.png)

Simple ray marching renderer in Python, currently supporting
- Spheres
- Cubes

Has customizable materials leveraging a texture system as well as lighting.

Scene customization is done inside `main.py`, where you can change the definition of `scene = Scene(...)` to add/edit objects, materials, etc.

to render the scene, `cd src && uv run main.py`, and it will output to `src/output.png`.
 - make sure you have `uv` installed, and run `uv sync` to install dependencies. (or you can do it manually by referencing `pyproject.toml`)

The renderer is CPU only, and not very optimized, so in general it is pretty slow, serving mostly as a learning exercise.