"""Whitted-style recursive tracer: shading, shadows, mirror reflection.

For each ray: find the nearest hit, shade it with ambient + Lambert diffuse
+ Blinn-Phong specular from every light (skipping lights blocked by a
shadow ray), then — while depth remains and the material is reflective —
blend in the colour of the reflected ray. Recursion is hard-capped by
``max_depth``, so a mirror facing a mirror still terminates.
"""

from __future__ import annotations

import numpy as np

from .geometry import Hit, nearest_hit
from .scene import Scene
from .vec import Vec3, normalize, reflect

# Offset secondary-ray origins off the surface to avoid self-intersection
# ("shadow acne" / reflection acne) without visibly moving the origin.
SURFACE_EPS = 1e-4


class RayStats:
    """Mutable counters so tests can prove the depth cap bounds the work."""

    def __init__(self) -> None:
        self.primary = 0
        self.shadow = 0
        self.reflection = 0

    @property
    def total(self) -> int:
        return self.primary + self.shadow + self.reflection


def _in_shadow(scene: Scene, point: Vec3, normal: Vec3, light_pos: Vec3,
               stats: RayStats) -> bool:
    to_light = light_pos - point
    dist = float(np.linalg.norm(to_light))
    direction = to_light / dist
    origin = point + normal * SURFACE_EPS
    stats.shadow += 1
    hit = nearest_hit(list(scene.objects), origin, direction)
    return hit is not None and hit.t < dist


def _shade(scene: Scene, hit: Hit, view_dir: Vec3, stats: RayStats) -> Vec3:
    obj = scene.objects[hit.index]
    mat = scene.materials[hit.index]
    base = mat.color_at(obj, hit.point)
    colour = mat.ambient * scene.ambient_light * base
    view = -view_dir  # from surface toward the eye
    for light in scene.lights:
        if _in_shadow(scene, hit.point, hit.normal, light.position, stats):
            continue
        to_light = normalize(light.position - hit.point)
        diff = max(0.0, float(np.dot(hit.normal, to_light)))
        colour = colour + mat.diffuse * diff * light.intensity * light.color * base
        if mat.specular > 0.0:
            half = normalize(to_light + view)
            spec = max(0.0, float(np.dot(hit.normal, half))) ** mat.shininess
            colour = colour + mat.specular * spec * light.intensity * light.color
    return colour


def trace(scene: Scene, origin: Vec3, direction: Vec3, max_depth: int = 3,
          stats: RayStats | None = None, _depth: int = 0) -> Vec3:
    """Trace one ray and return its linear-RGB colour."""
    if stats is None:
        stats = RayStats()
    if _depth == 0:
        stats.primary += 1
    hit = nearest_hit(list(scene.objects), origin, direction)
    if hit is None:
        return scene.background(direction)
    colour = _shade(scene, hit, direction, stats)
    mat = scene.materials[hit.index]
    if mat.reflectivity > 0.0 and _depth < max_depth:
        refl_dir = reflect(direction, hit.normal)
        refl_origin = hit.point + hit.normal * SURFACE_EPS
        stats.reflection += 1
        reflected = trace(scene, refl_origin, refl_dir, max_depth, stats, _depth + 1)
        colour = (1.0 - mat.reflectivity) * colour + mat.reflectivity * reflected
    return colour
