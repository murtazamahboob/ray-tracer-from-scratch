"""Ray/object intersection: spheres and planes, from the quadratic formula.

A ray is ``origin + t * direction`` with a unit direction. Each primitive
returns the nearest hit with ``t > T_MIN`` (or ``None``). ``T_MIN`` keeps a
surface from intersecting itself when a secondary ray starts exactly on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vec import Vec3, normalize

T_MIN = 1e-4


@dataclass(frozen=True)
class Hit:
    """One intersection: distance, point, surface normal, primitive index."""

    t: float
    point: Vec3
    normal: Vec3
    index: int


@dataclass(frozen=True)
class Sphere:
    center: Vec3
    radius: float

    def intersect(self, origin: Vec3, direction: Vec3, index: int) -> Hit | None:
        oc = origin - self.center
        b = float(np.dot(oc, direction))
        c = float(np.dot(oc, oc)) - self.radius * self.radius
        disc = b * b - c
        if disc < 0.0:
            return None
        root = float(np.sqrt(disc))
        t = -b - root
        if t <= T_MIN:
            t = -b + root  # ray starts inside: take the far wall
        if t <= T_MIN:
            return None
        point = origin + t * direction
        normal = normalize(point - self.center)
        return Hit(t=t, point=point, normal=normal, index=index)


@dataclass(frozen=True)
class Plane:
    """Infinite plane through ``point`` with unit ``normal``.

    With ``checker`` set to a square size, :meth:`color_at` alternates two
    colours in a checkerboard — the classic way to make perspective and
    shadows visible on a ground plane.
    """

    point: Vec3
    normal: Vec3
    checker: float | None = None

    def intersect(self, origin: Vec3, direction: Vec3, index: int) -> Hit | None:
        denom = float(np.dot(direction, self.normal))
        if abs(denom) < 1e-12:
            return None  # parallel
        t = float(np.dot(self.point - origin, self.normal)) / denom
        if t <= T_MIN:
            return None
        point = origin + t * direction
        return Hit(t=t, point=point, normal=self.normal.copy(), index=index)

    def checker_parity(self, point: Vec3) -> int:
        """0/1 checker square at ``point`` (plane-local x/z for a y-up plane)."""
        if self.checker is None:
            return 0
        ix = int(np.floor(point[0] / self.checker))
        iz = int(np.floor(point[2] / self.checker))
        return (ix + iz) % 2


def nearest_hit(
    objects: list, origin: Vec3, direction: Vec3
) -> Hit | None:
    """Nearest intersection over all primitives, or ``None``."""
    best: Hit | None = None
    for i, obj in enumerate(objects):
        hit = obj.intersect(origin, direction, i)
        if hit is not None and (best is None or hit.t < best.t):
            best = hit
    return best
