"""Splat occupancy on synthetic Gaussians (CPU)."""

import numpy as np
import pytest

pytest.importorskip("torch")

from msg_data import geometry as G  # noqa: E402
from msg_data.interiorgs.occupancy import (WorldGrid, load_occupancy, save_occupancy, splat_coverage,  # noqa: E402
                                           to_robot_grid)


def sheet(x, y, z, sigma_xy, sigma_z, opacity=1.0, step=None):
    """A flat sheet of Gaussians covering [x0, x1] x [y0, y1] at height z."""
    step = step or sigma_xy
    gx, gy = np.meshgrid(np.arange(x[0], x[1] + 1e-9, step), np.arange(y[0], y[1] + 1e-9, step))
    n = gx.size
    return {"xyz": np.stack([gx.ravel(), gy.ravel(), np.full(n, z)], 1).astype(np.float32),
            "scale": np.tile([sigma_xy, sigma_xy, sigma_z], (n, 1)).astype(np.float32),
            "quat": np.tile([1.0, 0, 0, 0], (n, 1)).astype(np.float32),
            "opacity": np.full(n, opacity, np.float32), "sh": np.zeros((n, 16, 3), np.float32)}


def cat(*gs):
    return {k: np.concatenate([g[k] for g in gs]) for k in gs[0]}


@pytest.fixture
def scene_gaussians():
    return cat(
        sheet((0, 4), (0, 3), 0.0, 0.02, 1e-4),            # floor: below the band
        sheet((1.0, 2.0), (1.0, 1.5), 0.75, 0.02, 0.005),  # table top at 0.75 m: an overhang
        sheet((3.0, 3.5), (0.5, 1.0), 1.6, 0.02, 0.005),   # shelf at 1.6 m: above the robot
        sheet((0.5, 0.5), (2.5, 2.5), 0.3, 0.01, 0.01),    # one small object at 0.3 m
        sheet((2.5, 3.0), (2.0, 2.5), 0.5, 0.02, 0.01, opacity=0.1),  # faint blob: ignored
        sheet((0.2, 0.8), (0.2, 0.8), 0.035, 0.02, 0.01),  # carpet top at 3.5 cm, spread reaching 5.5 cm: floor
    )


def test_band_footprints(scene_gaussians):
    grid = WorldGrid(0.0, 0.0, 0.02, 150, 200)
    occ = splat_coverage(scene_gaussians, grid, 0.05, 1.0, k_sigma=2.0, min_opacity=0.5, device="cpu") >= 1
    ctr = np.stack(np.meshgrid(np.arange(200) * 0.02 + 0.01, np.arange(150) * 0.02 + 0.01), -1)
    table = (ctr[..., 0] > 1.0) & (ctr[..., 0] < 2.0) & (ctr[..., 1] > 1.0) & (ctr[..., 1] < 1.5)
    near_table = (ctr[..., 0] > 0.94) & (ctr[..., 0] < 2.06) & (ctr[..., 1] > 0.94) & (ctr[..., 1] < 1.56)
    assert occ[table].all()                      # the whole table footprint
    r, c = grid.cell_of(np.array([0.5, 2.5]))
    assert occ[r, c]                             # the small object marks its cell
    small = (np.abs(ctr[..., 0] - 0.5) < 0.06) & (np.abs(ctr[..., 1] - 2.5) < 0.06)
    assert not (occ & ~near_table & ~small).any()  # nothing else: floor, shelf and faint blob excluded


def test_save_load_and_robot_grid(tmp_path, scene_gaussians):
    grid = WorldGrid(0.0, 0.0, 0.02, 150, 200)
    occupied = splat_coverage(scene_gaussians, grid, 0.05, 1.0, device="cpu") >= 1
    occ = {"occupied": occupied, "grid": grid, "params": {"k": 2.0}}
    save_occupancy(tmp_path / "s.npz", occ)
    back = load_occupancy(tmp_path / "s.npz")
    assert np.array_equal(back["occupied"], occupied) and back["grid"] == grid and back["params"] == {"k": 2.0}
    # Robot standing at (0.5, 1.25) facing +x: the table starts 0.5 m ahead.
    T = np.eye(4)
    T[:3, 3] = [0.5, 1.25, 0.0]
    rg = G.Grid(res=0.02, forward=3.0, side=1.0)
    ob = to_robot_grid(back, rg, T)
    r, c = rg.cell_of(np.array([0.55, 0.0]))
    assert ob[r, c]
    r, c = rg.cell_of(np.array([0.4, 0.0]))
    assert not ob[r, c]
    cl = G.clearance(ob, rg)
    # The table edge is at 0.5 m; edge Gaussians spread the footprint by k * sigma (sigma
    # widened by half a cell): 2 * sqrt(0.02^2 + 0.01^2) = 4.5 cm.
    r, c = rg.cell_of(np.array([0.2, 0.0]))
    spread = 2 * np.hypot(0.02, 0.01)
    assert cl[r, c] == pytest.approx(0.3 - 0.01 - spread, abs=0.02)


def test_carpet_is_floor_only_with_strict_lower(scene_gaussians):
    grid = WorldGrid(0.0, 0.0, 0.02, 150, 200)
    r, c = grid.cell_of(np.array([0.5, 0.5]))
    strict = splat_coverage(scene_gaussians, grid, 0.05, 1.0, device="cpu")
    loose = splat_coverage(scene_gaussians, grid, 0.05, 1.0, strict_lower=False, device="cpu")
    assert strict[r, c] == 0 and loose[r, c] > 0
