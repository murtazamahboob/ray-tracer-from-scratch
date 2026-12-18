"""Benchmark gates, output writers, and CLI behaviour."""

import numpy as np

from raytracer.benchmark import run_benchmark
from raytracer.cli import main
from raytracer.render import render, rmse, to_bytes, to_ppm, to_svg
from raytracer.scene import still_life_scene


def test_benchmark_all_gates_pass():
    result = run_benchmark()
    assert result["all_pass"], result["gates"]
    assert result["fine_rmse"] < result["coarse_rmse"]


def test_to_bytes_clamps_and_gammas():
    img = np.array([[[-1.0, 0.0, 0.25], [1.0, 2.0, 0.5]]])
    out = to_bytes(img)
    assert out.dtype == np.uint8
    assert out[0, 0, 0] == 0
    assert out[0, 1, 0] == 255
    assert out[0, 1, 1] == 255  # clamped from 2.0


def test_ppm_header_and_pixel_count():
    scene = still_life_scene()
    img, _ = render(scene, 8, 6, samples_per_axis=1)
    text = to_ppm(img)
    lines = text.splitlines()
    assert lines[0] == "P3"
    assert lines[1] == "8 6"
    assert lines[2] == "255"
    assert len(lines) == 3 + 6
    assert len(lines[3].split()) == 8 * 3


def test_svg_has_one_rect_per_pixel():
    scene = still_life_scene()
    img, _ = render(scene, 8, 6, samples_per_axis=1)
    svg = to_svg(img, cell=4)
    assert svg.count("<rect") == 8 * 6
    assert svg.startswith("<svg")


def test_rmse_zero_for_identical_and_rejects_shape_mismatch():
    a = np.zeros((2, 2, 3))
    assert rmse(a, a) == 0.0
    try:
        rmse(a, np.zeros((3, 3, 3)))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on shape mismatch")


def test_cli_benchmark_exit_zero(capsys):
    assert main(["benchmark"]) == 0
    out = capsys.readouterr().out
    assert "ALL PASS" in out


def test_cli_demo_writes_files(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "still_life.ppm").exists()
    assert (tmp_path / "still_life.svg").exists()
    assert (tmp_path / "demo_report.txt").exists()
    out = capsys.readouterr().out
    assert "rays cast:" in out
