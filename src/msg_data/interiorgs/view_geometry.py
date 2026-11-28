"""Per-view floor geometry for InteriorGS: what the camera sees (from the rendered depth) and
where obstacles are (from the scene's splat occupancy, ``occupancy.py``).

- ``visible``: grid cells whose floor the camera sees (``geometry.visible_floor``), with
  depth below the floor counted as floor (shiny-floor reflections).
- ``obstacle``: cells occupied in the obstacle band (5 cm to robot height) according to the
  splats' 3D positions, whether the camera sees the obstacle or not.
- ``free``: visible and not occupied. Floor seen under an overhang (a table top, a chair seat)
  is visible but not free.
- ``clearance``: distance from each cell to the nearest obstacle cell.

All grids are in the robot frame (``geometry``): origin on the floor below the camera, x
forward, y left.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import geometry as G
from ..dataset import read_depth, read_meta
from .occupancy import build_scene_occupancy, load_occupancy, occupancy_params, save_occupancy, to_robot_grid
from .scene import Scene


def scene_occupancy(scene_id: str, cfg) -> dict:
    """The scene's cached splat occupancy, built (and cached) if missing or stale."""
    path = Path(cfg.occupancy.cache_dir) / f"{scene_id}.npz"
    if path.exists():
        occ = load_occupancy(path)
        if occ["params"] == occupancy_params(cfg):
            return occ
    occ = build_scene_occupancy(Scene(scene_id), cfg)
    save_occupancy(path, occ)
    return occ


def view_geometry(view_dir, cfg, occ: dict | None = None) -> dict:
    meta, depth = read_meta(view_dir), read_depth(view_dir)
    g = cfg.geometry
    grid = G.Grid(g.grid_res_m, g.grid_forward_m, g.grid_side_m)
    K, T = np.asarray(meta["camera"]["K"]), np.asarray(meta["T_world_cam"])
    px = G.classify_pixels(depth, K, T, G.FLOOR_Z0, g.obstacle_min_m, g.robot_height_m, g.below_is_floor)
    visible = G.visible_floor(px["classes"], depth, K, px["T_robot_cam"], grid)
    occ = occ if occ is not None else scene_occupancy(meta["scene"], cfg)
    obstacle = to_robot_grid(occ, grid, px["T_world_robot"])
    return {"meta": meta, "depth": depth, "grid": grid, "pixels": px, "visible": visible, "obstacle": obstacle,
            "free": visible & ~obstacle, "clearance": G.clearance(obstacle, grid)}
