"""Ray Tracer from Scratch — Whitted-style ray tracing in pure NumPy.

Public API: build the bundled scene with :func:`still_life_scene`, render it
with :func:`render`, and write text-friendly images with
:func:`to_ppm` / :func:`to_svg`.
"""

from .geometry import Hit, Plane, Sphere
from .render import render, to_ppm, to_svg
from .scene import Camera, Material, PointLight, Scene, still_life_scene
from .tracer import trace

__all__ = [
    "Camera",
    "Hit",
    "Material",
    "Plane",
    "PointLight",
    "Scene",
    "Sphere",
    "render",
    "still_life_scene",
    "to_ppm",
    "to_svg",
    "trace",
]
