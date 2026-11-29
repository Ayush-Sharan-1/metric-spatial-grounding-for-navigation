"""Per-view floor geometry for InteriorGS: what the camera sees (from the rendered depth) and
where obstacles are (from the scene's splat occupancy, ``occupancy.py``).

- ``visible``: grid cells whose floor the camera sees (``geometry.visible_floor``), with
  depth below the floor counted as floor (shiny-floor reflections), and depth "obstacles"
  overruled where the 3D occupancy is free along the whole ray down to the floor
  (``geometry.overrule_obstacle_noise``; depth noise, worst near low cameras).
- ``obstacle``: cells occupied in the obstacle band (5 cm to robot height) according to the
  splats' 3D positions, whether the camera sees the obstacle or not.
- ``free``: visible and not occupied. Floor seen under an overhang (a table top, a chair seat)
  is visible but not free.
- ``clearance``: distance from each cell to the nearest obstacle cell.

All grids are in the robot frame (``geometry``): origin on the floor below the camera, x
forward, y left.

The overrule test is almost all of the cost (about 1 s per 640x480 view; the rest is about
0.05 s). With ``cache_dir`` its per-pixel result is saved per view (``<view>.npz``, about
40 KB) with the settings it depends on (``geometry_params``) and a checksum of the depth image,
and reused while both match; otherwise it is recomputed and the file replaced.
"""

from __future__ import annotations

import json
import os
import zlib
from dataclasses import asdict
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


OVERRULE_MARGIN_M, OVERRULE_STEPS = 0.04, 64
GEOMETRY_CACHE_VERSION = 1


def geometry_params(cfg) -> dict:
    """The settings a view's cached overrule mask depends on, from a ``data_config.DataCfg``."""
    return {"version": GEOMETRY_CACHE_VERSION, "geometry": asdict(cfg.geometry), "occupancy": occupancy_params(cfg),
            "overrule_margin_m": OVERRULE_MARGIN_M, "overrule_steps": OVERRULE_STEPS}


def _depth_crc(depth: np.ndarray) -> int:
    return zlib.crc32(np.ascontiguousarray(depth, dtype=np.float32).tobytes())


def _load_noise(path: Path, params: dict, crc: int, shape) -> np.ndarray | None:
    try:
        with np.load(path) as z:
            if json.loads(str(z["params"])) != params or int(z["depth_crc"]) != crc:
                return None
            return np.unpackbits(z["noise"], count=int(np.prod(shape))).reshape(shape).astype(bool)
    except (OSError, KeyError, ValueError):
        return None


def _save_noise(path: Path, noise: np.ndarray, params: dict, crc: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, noise=np.packbits(noise.ravel()), params=json.dumps(params, sort_keys=True), depth_crc=crc)
    os.replace(tmp, path)


def view_geometry(view_dir, cfg, occ: dict | None = None, cache_dir=None) -> dict:
    """Per-view geometry (see the module docstring). ``cache_dir``: where to keep the overrule
    masks (e.g. ``<run>/cache/geometry``); None computes them every time."""
    view_dir = Path(view_dir)
    meta, depth = read_meta(view_dir), read_depth(view_dir)
    g = cfg.geometry
    grid = G.Grid(g.grid_res_m, g.grid_forward_m, g.grid_side_m)
    K, T = np.asarray(meta["camera"]["K"]), np.asarray(meta["T_world_cam"])
    px = G.classify_pixels(depth, K, T, G.FLOOR_Z0, g.obstacle_min_m, g.robot_height_m, g.below_is_floor)
    occ = occ if occ is not None else scene_occupancy(meta["scene"], cfg)
    obstacle = to_robot_grid(occ, grid, px["T_world_robot"])
    noise = None
    if g.overrule_depth_noise:
        if cache_dir is not None:
            path, params, crc = Path(cache_dir) / f"{view_dir.name}.npz", json.loads(json.dumps(geometry_params(cfg))), _depth_crc(depth)
            noise = _load_noise(path, params, crc, depth.shape) if path.exists() else None
        if noise is None:
            noise = G.overrule_obstacle_noise(px, obstacle, grid, float(px["T_robot_cam"][2, 3]),
                                              margin_m=OVERRULE_MARGIN_M, n_steps=OVERRULE_STEPS)
            if cache_dir is not None:
                _save_noise(path, noise, params, crc)
    visible = G.visible_floor(px["classes"], depth, K, px["T_robot_cam"], grid, sees_floor=noise)
    return {"meta": meta, "depth": depth, "grid": grid, "pixels": px, "depth_noise": noise, "visible": visible,
            "obstacle": obstacle, "free": visible & ~obstacle, "clearance": G.clearance(obstacle, grid)}
