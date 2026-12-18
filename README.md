# Ray Tracer from Scratch — Whitted-Style Ray Tracing in Pure NumPy

A Whitted-style ray tracer built from scratch in pure NumPy (no graphics
libraries, no API key, fully offline): rays are cast from a pinhole camera
through every pixel, intersected analytically with spheres and planes,
shaded with Lambert diffuse + Blinn-Phong specular light, tested for hard
shadows, and reflected off mirror surfaces with bounded recursion. The
bundled scene is a fictional still life defined entirely in code — a
checkerboard ground plane and four spheres under one point light — and the
output is text-friendly ASCII PPM plus an SVG preview, so no binary assets
are committed.

Every pixel in this project is **computed in code** from fixed scene
parameters (no textures, no model files, no downloads). The demo proves
the intersection maths, shading, shadows, and reflection are correct on a
small analytic scene — that is a statement about the code, not about
photorealistic rendering quality.

## Why this project is different

- **Intersections you can check by hand.** Sphere hits come from the
  quadratic formula and plane hits from the ray/plane equation; the test
  suite pins them to hand-computed cases (front hit at t=4, tangent at
  t=5, inside-out far wall, parallel miss) to within 1e-9.
- **Shadows and reflections are proved, not eyeballed.** A shadowed point
  must render darker than its lit twin, a mirror must reflect the red
  sphere behind the camera, and the reflection depth cap is verified by
  counting rays: depth 0 casts zero reflection rays, depth 2 casts at
  most two per primary ray.
- **Convergence is measured.** The benchmark renders the still life at
  1×1 and 3×3 samples per pixel against a 6×6 reference and reports RMSE:
  0.07965 → 0.02711. Finer deterministic grid supersampling must beat
  coarser sampling, or the benchmark fails. Rays/second is reported
  alongside, never gated — it depends on the machine.
- **Deterministic end to end.** Supersampling uses fixed sub-pixel offsets
  (no RNG anywhere), so two renders of the same scene are bit-identical
  (tested). Weights, scenes, and outputs need no seed management.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # numpy + pytest
.venv/bin/python -m pytest                  # run the test suite (27 tests)
python examples/demo.py                     # run the demo
```

Or use the CLI directly (after `pip install -e .`, or with `src` on
`PYTHONPATH`):

```bash
raytrace demo         # render 160x120 still life to outputs/ (PPM + SVG)
raytrace benchmark    # correctness + convergence benchmark (6 gates)
```

## Example output

```text
Ray Tracer from Scratch — demo (fictional still life, defined in code)
image: 160x120  samples/pixel: 4  max reflection depth: 3
rays cast: 136192 (primary 76800, shadow 55686, reflection 3706)
mean linear colour: R 0.3963  G 0.4335  B 0.5122
render time: 8.84s (15411 rays/s, machine-dependent)
wrote still_life.ppm, still_life.svg to outputs/
```

```text
Ray Tracer from Scratch — seeded benchmark (64x48 still life)
RMSE vs 6x6 reference: 1x1 0.07965 | 3x3 0.02711
3x3 render: 49004 rays at 15577 rays/s (reported, not gated)
  PASS  intersection_exact
  PASS  shadow_darker
  PASS  reflection_depth_capped
  PASS  convergence_improves
  PASS  render_deterministic
  PASS  image_finite_and_varied
ALL PASS
```

Render time and rays/second vary by machine; ray counts, mean colour, and
RMSE are deterministic.

## Architecture

| Piece | Implementation |
|---|---|
| Vectors | NumPy float64 3-vectors, normalize/reflect (`vec.py`) |
| Geometry | Sphere (quadratic) + plane (ray/plane eq.), checkerboard (`geometry.py`) |
| Scene | Materials, point light, pinhole camera, sky gradient (`scene.py`) |
| Shading | Ambient + Lambert + Blinn-Phong, shadow rays (`tracer.py`) |
| Reflection | Mirror blend, hard depth cap, ray counters (`tracer.py`) |
| Rendering | Fixed-grid supersampling, gamma 2.2, PPM P3 + SVG (`render.py`) |
| Benchmark | 6 gates + RMSE convergence vs 6×6 reference (`benchmark.py`) |

## Project structure

```text
ray-tracer-from-scratch/
├── examples/demo.py          # one-command demo
├── src/raytracer/
│   ├── vec.py                # vector helpers
│   ├── geometry.py           # sphere/plane intersection
│   ├── scene.py              # materials, lights, camera, still life
│   ├── tracer.py             # shading, shadows, reflection
│   ├── render.py             # sampling, PPM/SVG output
│   ├── benchmark.py          # correctness + convergence gates
│   └── cli.py                # raytrace demo / benchmark
└── tests/                    # 27 tests (geometry, tracer, benchmark/CLI)
```

## Honest limitations

- Analytic spheres and planes only — no triangles, meshes, textures, or
  refraction. It demonstrates Whitted ray tracing correctly; it does not
  render arbitrary 3D models and makes no claim to.
- Hard shadows from point lights only (no area lights or soft shadows),
  no global illumination, no Fresnel term on the mirror blend.
- Pure-Python ray loops at ~15k rays/s on the build machine: fine for
  stills at these sizes, not a real-time renderer.

## License

MIT — see `LICENSE`.
