"""Scene description: materials, lights, camera, and the bundled still life.

The scene is fictional and defined entirely in code: a checkerboard ground
plane, four spheres (matte, glossy, mirror, small accent), one point light,
and a pinhole camera. No model files, no textures, no downloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Plane, Sphere
from .vec import Vec3, normalize, vec


@dataclass(frozen=True)
class Material:
    """Blinn-Phong material in linear RGB (components in [0, 1]).

    ``reflectivity`` blends in the mirror-reflected colour: 0 is fully
    diffuse/specular, 1 is a perfect mirror. Checkerboard planes use
    ``color_b`` for odd squares.
    """

    color: Vec3
    ambient: float = 0.15
    diffuse: float = 0.85
    specular: float = 0.0
    shininess: float = 32.0
    reflectivity: float = 0.0
    color_b: Vec3 | None = None

    def color_at(self, obj: object, point: Vec3) -> Vec3:
        if isinstance(obj, Plane) and obj.checker is not None and self.color_b is not None:
            return self.color_b if obj.checker_parity(point) else self.color
        return self.color


@dataclass(frozen=True)
class PointLight:
    position: Vec3
    color: Vec3 = field(default_factory=lambda: vec(1.0, 1.0, 1.0))
    intensity: float = 1.0


@dataclass(frozen=True)
class Camera:
    """Pinhole camera: eye, look-at target, up hint, vertical FOV in degrees."""

    eye: Vec3
    look_at: Vec3
    up: Vec3 = field(default_factory=lambda: vec(0.0, 1.0, 0.0))
    fov_deg: float = 45.0

    def ray_direction(self, u: float, v: float, aspect: float) -> Vec3:
        """Unit direction through image-plane point ``(u, v)`` in [0, 1]^2.

        ``u`` runs left→right, ``v`` runs bottom→top.
        """
        forward = normalize(self.look_at - self.eye)
        right = normalize(np.cross(forward, self.up))
        true_up = np.cross(right, forward)
        half_h = float(np.tan(np.deg2rad(self.fov_deg) / 2.0))
        half_w = half_h * aspect
        x = (2.0 * u - 1.0) * half_w
        y = (2.0 * v - 1.0) * half_h
        return normalize(forward + x * right + y * true_up)


@dataclass(frozen=True)
class Scene:
    objects: tuple
    materials: tuple
    lights: tuple
    camera: Camera
    ambient_light: float = 1.0
    sky_top: Vec3 = field(default_factory=lambda: vec(0.25, 0.45, 0.75))
    sky_bottom: Vec3 = field(default_factory=lambda: vec(0.85, 0.90, 0.95))

    def background(self, direction: Vec3) -> Vec3:
        """Vertical sky gradient: horizon colour → zenith colour."""
        t = 0.5 * (float(direction[1]) + 1.0)
        t = min(1.0, max(0.0, t))
        return (1.0 - t) * self.sky_bottom + t * self.sky_top


def still_life_scene() -> Scene:
    """The bundled demo scene (fictional still life, defined in code)."""
    ground = Plane(point=vec(0.0, 0.0, 0.0), normal=vec(0.0, 1.0, 0.0), checker=1.0)
    ground_mat = Material(
        color=vec(0.85, 0.85, 0.85), color_b=vec(0.25, 0.25, 0.30),
        ambient=0.20, diffuse=0.80,
    )
    matte_red = Sphere(center=vec(-1.3, 0.7, -1.0), radius=0.7)
    matte_mat = Material(color=vec(0.75, 0.20, 0.15), ambient=0.15, diffuse=0.85)
    glossy_blue = Sphere(center=vec(0.2, 0.9, -2.2), radius=0.9)
    glossy_mat = Material(
        color=vec(0.15, 0.30, 0.80), ambient=0.12, diffuse=0.70,
        specular=0.60, shininess=64.0,
    )
    mirror = Sphere(center=vec(1.5, 0.6, -0.6), radius=0.6)
    mirror_mat = Material(
        color=vec(0.90, 0.90, 0.92), ambient=0.05, diffuse=0.10,
        specular=0.80, shininess=128.0, reflectivity=0.90,
    )
    accent = Sphere(center=vec(-0.4, 0.35, 0.6), radius=0.35)
    accent_mat = Material(
        color=vec(0.20, 0.70, 0.30), ambient=0.15, diffuse=0.80,
        specular=0.25, shininess=32.0,
    )
    light = PointLight(position=vec(3.0, 5.0, 2.0), intensity=1.0)
    camera = Camera(eye=vec(0.0, 1.6, 4.5), look_at=vec(0.0, 0.7, -1.0), fov_deg=45.0)
    return Scene(
        objects=(ground, matte_red, glossy_blue, mirror, accent),
        materials=(ground_mat, matte_mat, glossy_mat, mirror_mat, accent_mat),
        lights=(light,),
        camera=camera,
    )
