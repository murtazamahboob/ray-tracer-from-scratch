"""Seeded correctness + convergence benchmark.

Every gate checks a property that must hold if the maths is right:
hand-computed intersections match exactly, a shadowed point is darker than
its lit twin, the reflection depth cap bounds the ray count, finer
supersampling converges toward a high-sample reference, and two renders of
the same scene are bit-identical. Rays/second is reported, never gated —
it depends on the machine, not on correctness.
"""

from __future__ import annotations

import numpy as np

from .geometry import Plane, Sphere
from .render import render, rmse
from .scene import Camera, Material, PointLight, Scene, still_life_scene
from .tracer import RayStats, trace
from .vec import normalize, vec

# Small sizes keep the benchmark fast; the scene is edge-heavy (spheres on a
# checkerboard), so aliasing error is easy to measure.
BENCH_W, BENCH_H = 64, 48
REF_SAMPLES = 6
COARSE_SAMPLES = 1
FINE_SAMPLES = 3


def _intersection_exact() -> bool:
    sphere = Sphere(center=vec(0.0, 0.0, -5.0), radius=1.0)
    hit = sphere.intersect(vec(0.0, 0.0, 0.0), vec(0.0, 0.0, -1.0), 0)
    if hit is None or abs(hit.t - 4.0) > 1e-9:
        return False
    if not np.allclose(hit.point, vec(0.0, 0.0, -4.0), atol=1e-9):
        return False
    if not np.allclose(hit.normal, vec(0.0, 0.0, 1.0), atol=1e-9):
        return False
    plane = Plane(point=vec(0.0, 0.0, 0.0), normal=vec(0.0, 1.0, 0.0))
    phit = plane.intersect(vec(0.0, 2.0, 0.0), vec(0.0, -1.0, 0.0), 0)
    return phit is not None and abs(phit.t - 2.0) <= 1e-9


def _shadow_scene(with_occluder: bool) -> Scene:
    """Ground plane lit from above; optionally a sphere blocks the light."""
    ground = Plane(point=vec(0.0, 0.0, 0.0), normal=vec(0.0, 1.0, 0.0))
    ground_mat = Material(color=vec(0.8, 0.8, 0.8), ambient=0.10, diffuse=0.90)
    objects = [ground]
    materials = [ground_mat]
    if with_occluder:
        objects.append(Sphere(center=vec(0.0, 2.0, 0.0), radius=0.8))
        materials.append(Material(color=vec(0.5, 0.5, 0.5)))
    return Scene(
        objects=tuple(objects), materials=tuple(materials),
        lights=(PointLight(position=vec(0.0, 5.0, 0.0)),),
        camera=Camera(eye=vec(0.0, 1.0, 5.0), look_at=vec(0.0, 0.0, 0.0)),
    )


def _shadow_darker() -> bool:
    origin = vec(0.0, 1.0, 5.0)
    direction = normalize(vec(0.0, 0.0, 0.0) - origin)  # straight at origin point
    lit = trace(_shadow_scene(False), origin, direction, max_depth=0)
    shaded = trace(_shadow_scene(True), origin, direction, max_depth=0)
    return float(np.mean(shaded)) < float(np.mean(lit)) - 0.05


def _reflection_depth_capped() -> bool:
    scene = still_life_scene()
    origin = scene.camera.eye
    # Aim at the mirror sphere centre so a reflection must be cast.
    direction = normalize(vec(1.5, 0.6, -0.6) - origin)
    stats0 = RayStats()
    trace(scene, origin, direction, max_depth=0, stats=stats0)
    stats2 = RayStats()
    trace(scene, origin, direction, max_depth=2, stats=stats2)
    return stats0.reflection == 0 and 0 < stats2.reflection <= 2


def run_benchmark() -> dict:
    scene = still_life_scene()
    reference, ref_info = render(scene, BENCH_W, BENCH_H,
                                 samples_per_axis=REF_SAMPLES)
    coarse, _ = render(scene, BENCH_W, BENCH_H, samples_per_axis=COARSE_SAMPLES)
    fine, fine_info = render(scene, BENCH_W, BENCH_H, samples_per_axis=FINE_SAMPLES)
    coarse_rmse = rmse(coarse, reference)
    fine_rmse = rmse(fine, reference)

    again, _ = render(scene, BENCH_W, BENCH_H, samples_per_axis=FINE_SAMPLES)
    deterministic = bool(np.array_equal(fine, again))
    finite = bool(np.all(np.isfinite(fine)))
    varied = bool(float(np.std(fine)) > 0.05)

    gates = {
        "intersection_exact": bool(_intersection_exact()),
        "shadow_darker": bool(_shadow_darker()),
        "reflection_depth_capped": bool(_reflection_depth_capped()),
        "convergence_improves": bool(fine_rmse < coarse_rmse),
        "render_deterministic": deterministic,
        "image_finite_and_varied": bool(finite and varied),
    }
    return {
        "reference_samples": REF_SAMPLES,
        "coarse_rmse": coarse_rmse,
        "fine_rmse": fine_rmse,
        "fine_total_rays": fine_info["total_rays"],
        "fine_rays_per_second": fine_info["rays_per_second"],
        "reference_total_rays": ref_info["total_rays"],
        "gates": gates,
        "all_pass": all(gates.values()),
    }
