"""3D vector helpers on NumPy float64 arrays.

Vectors are plain ``np.ndarray`` of shape ``(3,)``. Keeping them as arrays
(rather than a custom class) makes the intersection maths read like the
textbook formulas it implements.
"""

from __future__ import annotations

import numpy as np

Vec3 = np.ndarray


def vec(x: float, y: float, z: float) -> Vec3:
    return np.array([float(x), float(y), float(z)], dtype=np.float64)


def normalize(v: Vec3) -> Vec3:
    """Return ``v`` scaled to unit length; the zero vector maps to itself."""
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v.copy()
    return v / n


def reflect(direction: Vec3, normal: Vec3) -> Vec3:
    """Mirror ``direction`` about unit ``normal``: d - 2(d·n)n."""
    return direction - 2.0 * float(np.dot(direction, normal)) * normal
