"""Image rendering: camera sampling, deterministic supersampling, output.

Anti-aliasing uses a fixed ``s × s`` grid of sub-pixel offsets (no RNG), so
the same scene always renders bit-identical pixels. Images are stored as
linear RGB floats; the PPM/SVG writers apply gamma 2.2 and clamp to bytes.
"""

from __future__ import annotations

import time

import numpy as np

from .scene import Scene
from .tracer import RayStats, trace


def render(scene: Scene, width: int, height: int, samples_per_axis: int = 1,
           max_depth: int = 3) -> tuple[np.ndarray, dict]:
    """Render ``scene``; returns (H×W×3 linear image, stats dict).

    Row 0 is the top of the image. Stats include ray counts by kind and
    wall-clock seconds (reported, never gated — it is machine-dependent).
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if samples_per_axis <= 0:
        raise ValueError("samples_per_axis must be positive")
    stats = RayStats()
    image = np.zeros((height, width, 3), dtype=np.float64)
    aspect = width / height
    start = time.perf_counter()
    for row in range(height):
        for col in range(width):
            acc = np.zeros(3, dtype=np.float64)
            for sy in range(samples_per_axis):
                for sx in range(samples_per_axis):
                    u = (col + (sx + 0.5) / samples_per_axis) / width
                    v = 1.0 - (row + (sy + 0.5) / samples_per_axis) / height
                    direction = scene.camera.ray_direction(u, v, aspect)
                    acc = acc + trace(scene, scene.camera.eye, direction,
                                      max_depth, stats)
            image[row, col] = acc / (samples_per_axis * samples_per_axis)
    elapsed = time.perf_counter() - start
    info = {
        "primary_rays": stats.primary,
        "shadow_rays": stats.shadow,
        "reflection_rays": stats.reflection,
        "total_rays": stats.total,
        "seconds": elapsed,
        "rays_per_second": stats.total / elapsed if elapsed > 0 else float("inf"),
    }
    return image, info


def to_bytes(image: np.ndarray) -> np.ndarray:
    """Linear RGB floats → uint8 display bytes (gamma 2.2, clamped)."""
    clipped = np.clip(image, 0.0, 1.0)
    return np.round(255.0 * clipped ** (1.0 / 2.2)).astype(np.uint8)


def to_ppm(image: np.ndarray) -> str:
    """ASCII PPM (P3) text — readable, diffable, no binary assets."""
    height, width = image.shape[0], image.shape[1]
    pixels = to_bytes(image)
    lines = ["P3", f"{width} {height}", "255"]
    for row in range(height):
        lines.append(" ".join(str(int(v)) for v in pixels[row].reshape(-1)))
    return "\n".join(lines) + "\n"


def to_svg(image: np.ndarray, cell: int = 4) -> str:
    """SVG preview: one rect per pixel (best at small sizes)."""
    height, width = image.shape[0], image.shape[1]
    pixels = to_bytes(image)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width * cell}" '
        f'height="{height * cell}" viewBox="0 0 {width * cell} {height * cell}">'
    ]
    for row in range(height):
        for col in range(width):
            r, g, b = (int(pixels[row, col, 0]), int(pixels[row, col, 1]),
                       int(pixels[row, col, 2]))
            parts.append(
                f'<rect x="{col * cell}" y="{row * cell}" width="{cell}" '
                f'height="{cell}" fill="rgb({r},{g},{b})"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square error between two same-shape images."""
    if a.shape != b.shape:
        raise ValueError("images must have the same shape")
    return float(np.sqrt(np.mean((a - b) ** 2)))
