"""Command-line interface: ``raytrace demo`` and ``raytrace benchmark``."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .benchmark import run_benchmark
from .render import render, to_ppm, to_svg
from .scene import still_life_scene

DEMO_W, DEMO_H, DEMO_SAMPLES, DEMO_DEPTH = 160, 120, 2, 3
SVG_W, SVG_H = 80, 60  # smaller render for a readable SVG preview


def _demo(out_dir: str) -> int:
    scene = still_life_scene()
    image, info = render(scene, DEMO_W, DEMO_H, samples_per_axis=DEMO_SAMPLES,
                         max_depth=DEMO_DEPTH)
    preview, _ = render(scene, SVG_W, SVG_H, samples_per_axis=DEMO_SAMPLES,
                        max_depth=DEMO_DEPTH)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "still_life.ppm"), "w", encoding="utf-8") as fh:
        fh.write(to_ppm(image))
    with open(os.path.join(out_dir, "still_life.svg"), "w", encoding="utf-8") as fh:
        fh.write(to_svg(preview, cell=6))

    mean_colour = image.reshape(-1, 3).mean(axis=0)
    lines = [
        "Ray Tracer from Scratch — demo (fictional still life, defined in code)",
        f"image: {DEMO_W}x{DEMO_H}  samples/pixel: {DEMO_SAMPLES * DEMO_SAMPLES}  "
        f"max reflection depth: {DEMO_DEPTH}",
        f"rays cast: {info['total_rays']} (primary {info['primary_rays']}, "
        f"shadow {info['shadow_rays']}, reflection {info['reflection_rays']})",
        f"mean linear colour: R {mean_colour[0]:.4f}  G {mean_colour[1]:.4f}  "
        f"B {mean_colour[2]:.4f}",
        f"render time: {info['seconds']:.2f}s "
        f"({info['rays_per_second']:.0f} rays/s, machine-dependent)",
        f"wrote still_life.ppm, still_life.svg to {out_dir}/",
    ]
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "demo_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report)
    print(report, end="")
    return 0


def _benchmark() -> int:
    result = run_benchmark()
    print("Ray Tracer from Scratch — seeded benchmark (64x48 still life)")
    print(f"RMSE vs {result['reference_samples']}x{result['reference_samples']} "
          f"reference: 1x1 {result['coarse_rmse']:.5f} | "
          f"3x3 {result['fine_rmse']:.5f}")
    print(f"3x3 render: {result['fine_total_rays']} rays at "
          f"{result['fine_rays_per_second']:.0f} rays/s (reported, not gated)")
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("ALL PASS" if result["all_pass"] else "FAILURES PRESENT")
    return 0 if result["all_pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="raytrace", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="render the still life to PPM + SVG")
    demo.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    sub.add_parser("benchmark", help="run the correctness/convergence benchmark")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _demo(args.out)
    return _benchmark()


if __name__ == "__main__":
    sys.exit(main())
