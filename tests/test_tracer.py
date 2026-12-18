"""Tracer: shadows, reflection depth cap, background, determinism."""

import numpy as np

from raytracer.geometry import Plane, Sphere
from raytracer.render import render
from raytracer.scene import Camera, Material, PointLight, Scene, still_life_scene
from raytracer.tracer import RayStats, trace
from raytracer.vec import normalize, vec


def _ground_scene(with_occluder: bool) -> Scene:
    ground = Plane(point=vec(0, 0, 0), normal=vec(0, 1, 0))
    mat = Material(color=vec(0.8, 0.8, 0.8), ambient=0.10, diffuse=0.90)
    objects, materials = [ground], [mat]
    if with_occluder:
        objects.append(Sphere(center=vec(0, 2, 0), radius=0.8))
        materials.append(Material(color=vec(0.5, 0.5, 0.5)))
    return Scene(
        objects=tuple(objects), materials=tuple(materials),
        lights=(PointLight(position=vec(0, 5, 0)),),
        camera=Camera(eye=vec(0, 1, 5), look_at=vec(0, 0, 0)),
    )


def test_shadowed_point_is_darker_than_lit_twin():
    origin = vec(0, 1, 5)
    direction = normalize(vec(0, 0, 0) - origin)
    lit = trace(_ground_scene(False), origin, direction, max_depth=0)
    shaded = trace(_ground_scene(True), origin, direction, max_depth=0)
    assert float(np.mean(shaded)) < float(np.mean(lit)) - 0.05


def test_reflection_depth_zero_casts_no_reflection_rays():
    scene = still_life_scene()
    direction = normalize(vec(1.5, 0.6, -0.6) - scene.camera.eye)
    stats = RayStats()
    trace(scene, scene.camera.eye, direction, max_depth=0, stats=stats)
    assert stats.reflection == 0
    assert stats.primary == 1


def test_reflection_depth_cap_bounds_ray_count():
    scene = still_life_scene()
    direction = normalize(vec(1.5, 0.6, -0.6) - scene.camera.eye)
    stats = RayStats()
    trace(scene, scene.camera.eye, direction, max_depth=2, stats=stats)
    assert 0 < stats.reflection <= 2


def test_mirror_reflects_red_sphere_colour():
    # Mirror at origin facing +z; red sphere behind the camera side so the
    # reflected ray (bouncing back toward +z) hits it.
    mirror = Sphere(center=vec(0, 0, 0), radius=1.0)
    mirror_mat = Material(color=vec(0.9, 0.9, 0.9), ambient=0.0, diffuse=0.0,
                          reflectivity=1.0)
    red = Sphere(center=vec(0, 0, 4), radius=1.0)
    red_mat = Material(color=vec(0.8, 0.1, 0.1), ambient=0.5, diffuse=0.5)
    scene = Scene(
        objects=(mirror, red), materials=(mirror_mat, red_mat),
        lights=(PointLight(position=vec(2, 3, 4)),),
        camera=Camera(eye=vec(0, 0, 3), look_at=vec(0, 0, 0)),
    )
    # Ray from just beside the red sphere toward the mirror centre.
    origin = vec(0.3, 0, 3)
    direction = normalize(vec(0, 0, -1) - origin + vec(0, 0, 0))  # toward mirror front
    direction = normalize(vec(0, 0, 0) - origin)
    colour = trace(scene, origin, direction, max_depth=2)
    assert colour[0] > colour[1]  # reddish, not grey/sky
    assert colour[0] > 0.1


def test_background_gradient_top_differs_from_bottom():
    scene = still_life_scene()
    up = trace(scene, vec(0, 10, 10), vec(0, 1, 0), max_depth=0)
    down = trace(scene, vec(0, 10, 10), vec(0, -1, 0), max_depth=0)
    # Looking down from high above hits the ground plane, so compare the
    # background function directly for the pure-sky case.
    sky_up = scene.background(vec(0, 1, 0))
    sky_down = scene.background(vec(0, -1, 0))
    assert not np.allclose(sky_up, sky_down)
    assert np.allclose(up, sky_up)


def test_render_is_deterministic():
    scene = still_life_scene()
    a, _ = render(scene, 32, 24, samples_per_axis=2)
    b, _ = render(scene, 32, 24, samples_per_axis=2)
    assert np.array_equal(a, b)


def test_render_counts_primary_rays():
    scene = still_life_scene()
    _, info = render(scene, 16, 12, samples_per_axis=2)
    assert info["primary_rays"] == 16 * 12 * 4
    assert info["total_rays"] >= info["primary_rays"]


def test_render_rejects_bad_sizes():
    scene = still_life_scene()
    for kwargs in ({"width": 0, "height": 10}, {"width": 10, "height": 0},
                   {"width": 10, "height": 10, "samples_per_axis": 0}):
        try:
            render(scene, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
