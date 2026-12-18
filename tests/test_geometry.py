"""Geometry: hand-computed intersections, normals, reflection, checker."""

import numpy as np
import pytest

from raytracer.geometry import Plane, Sphere, nearest_hit
from raytracer.vec import normalize, reflect, vec


def test_sphere_hit_front_exact():
    s = Sphere(center=vec(0, 0, -5), radius=1.0)
    hit = s.intersect(vec(0, 0, 0), vec(0, 0, -1), 0)
    assert hit is not None
    assert hit.t == pytest.approx(4.0, abs=1e-9)
    assert np.allclose(hit.point, vec(0, 0, -4), atol=1e-9)
    assert np.allclose(hit.normal, vec(0, 0, 1), atol=1e-9)


def test_sphere_miss():
    s = Sphere(center=vec(0, 0, -5), radius=1.0)
    assert s.intersect(vec(0, 0, 0), vec(0, 1, 0), 0) is None


def test_sphere_tangent():
    s = Sphere(center=vec(0, 0, -5), radius=1.0)
    hit = s.intersect(vec(1, 0, 0), vec(0, 0, -1), 0)
    assert hit is not None
    assert hit.t == pytest.approx(5.0, abs=1e-9)


def test_sphere_from_inside_takes_far_wall():
    s = Sphere(center=vec(0, 0, 0), radius=2.0)
    hit = s.intersect(vec(0, 0, 0), vec(0, 0, -1), 0)
    assert hit is not None
    assert hit.t == pytest.approx(2.0, abs=1e-9)


def test_sphere_behind_ray_misses():
    s = Sphere(center=vec(0, 0, 5), radius=1.0)
    assert s.intersect(vec(0, 0, 0), vec(0, 0, -1), 0) is None


def test_plane_hit_exact():
    p = Plane(point=vec(0, 0, 0), normal=vec(0, 1, 0))
    hit = p.intersect(vec(0, 3, 0), vec(0, -1, 0), 0)
    assert hit is not None
    assert hit.t == pytest.approx(3.0, abs=1e-9)
    assert np.allclose(hit.normal, vec(0, 1, 0), atol=1e-9)


def test_plane_parallel_misses():
    p = Plane(point=vec(0, 0, 0), normal=vec(0, 1, 0))
    assert p.intersect(vec(0, 1, 0), vec(1, 0, 0), 0) is None


def test_plane_behind_ray_misses():
    p = Plane(point=vec(0, 0, 0), normal=vec(0, 1, 0))
    assert p.intersect(vec(0, 1, 0), vec(0, 1, 0), 0) is None


def test_nearest_hit_picks_closer_sphere():
    near = Sphere(center=vec(0, 0, -3), radius=1.0)
    far = Sphere(center=vec(0, 0, -6), radius=1.0)
    hit = nearest_hit([far, near], vec(0, 0, 0), vec(0, 0, -1))
    assert hit is not None
    assert hit.index == 1
    assert hit.t == pytest.approx(2.0, abs=1e-9)


def test_sphere_normal_is_unit_and_outward():
    s = Sphere(center=vec(1, 2, 3), radius=2.0)
    hit = s.intersect(vec(1, 2, 10), vec(0, 0, -1), 0)
    assert hit is not None
    assert np.linalg.norm(hit.normal) == pytest.approx(1.0, abs=1e-9)
    assert np.dot(hit.normal, hit.point - s.center) > 0


def test_reflect_formula():
    d = normalize(vec(1, -1, 0))
    r = reflect(d, vec(0, 1, 0))
    assert np.allclose(r, normalize(vec(1, 1, 0)), atol=1e-9)
    assert np.linalg.norm(r) == pytest.approx(1.0, abs=1e-9)


def test_checker_parity_alternates():
    p = Plane(point=vec(0, 0, 0), normal=vec(0, 1, 0), checker=1.0)
    assert p.checker_parity(vec(0.5, 0, 0.5)) == 0
    assert p.checker_parity(vec(1.5, 0, 0.5)) == 1
    assert p.checker_parity(vec(1.5, 0, 1.5)) == 0
    assert p.checker_parity(vec(-0.5, 0, 0.5)) == 1
