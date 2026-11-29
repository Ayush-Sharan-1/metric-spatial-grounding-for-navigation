"""Floor geometry from a depth image (dataset-agnostic): pixel classes, the robot floor frame,
a top-down obstacle grid, visible floor and clearance.

Conventions: OpenCV camera (x right, y down, z forward), pixel centres at integer coordinates,
depth = z-depth in metres (0 or non-finite = invalid). ``T_world_cam`` maps camera to world
coordinates. The floor is a plane ``(n, d)`` in world coordinates with ``n . p + d`` = height
above the floor (``n`` unit, pointing up).

Robot frame: origin on the floor directly below the camera, x forward (the camera's optical
axis projected onto the floor), y left, z up. Distances in prompts are measured from this
origin (design, Section 2).

Obstacle = anything between ``obstacle_min_m`` above the floor and the robot height. Points
lower than that are floor (rugs are floor); higher points are ignored (but still occlude).
Points more than ``obstacle_min_m`` below the floor are floor too by default
(``below_is_floor``): on a solid floor the ray must have hit it, and splat renders put
reflections of shiny floors below the floor (30% of open floor in the Phase 1 pilot). No
InteriorGS stairs go below the floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNKNOWN, FLOOR, OBSTACLE, ABOVE, BELOW = 0, 1, 2, 3, 4
CLASS_NAMES = {UNKNOWN: "unknown", FLOOR: "floor", OBSTACLE: "obstacle", ABOVE: "above robot", BELOW: "below floor"}
FLOOR_Z0 = (np.array([0.0, 0.0, 1.0]), 0.0)  # z-up world with the floor at z = 0 (InteriorGS)


def backproject(depth: np.ndarray, K) -> np.ndarray:
    """Camera-frame points (H, W, 3); NaN where the depth is invalid."""
    K = np.asarray(K, dtype=np.float64)
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
    return np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)


def transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    return points @ T[:3, :3].T + T[:3, 3]


def robot_frame(T_world_cam, plane=FLOOR_Z0) -> np.ndarray:
    """T_world_robot (4x4): origin = camera centre dropped onto the floor plane, x = optical axis
    projected onto the floor, z = floor normal."""
    T = np.asarray(T_world_cam, dtype=np.float64)
    n, d = np.asarray(plane[0], dtype=np.float64), float(plane[1])
    c = T[:3, 3]
    origin = c - (n @ c + d) * n
    f = T[:3, 2] - (T[:3, 2] @ n) * n
    if np.linalg.norm(f) < 1e-6:
        raise ValueError("camera looks straight up or down; forward is undefined")
    x = f / np.linalg.norm(f)
    y = np.cross(n, x)
    out = np.eye(4)
    out[:3, 0], out[:3, 1], out[:3, 2], out[:3, 3] = x, y, n, origin
    return out


def classify_pixels(depth, K, T_world_cam, plane=FLOOR_Z0, obstacle_min_m: float = 0.05,
                    robot_height_m: float = 1.0, below_is_floor: bool = True) -> dict:
    """Per-pixel ``classes`` (UNKNOWN/FLOOR/OBSTACLE/ABOVE/BELOW), ``height`` above the floor (m)
    and ``points_robot`` (H, W, 3) in the robot frame."""
    T_world_robot = robot_frame(T_world_cam, plane)
    T_robot_cam = np.linalg.inv(T_world_robot) @ np.asarray(T_world_cam, dtype=np.float64)
    pr = transform(backproject(depth, K), T_robot_cam)
    h = pr[..., 2]
    cls = np.full(depth.shape, UNKNOWN, np.uint8)
    valid = np.isfinite(h)
    cls[valid & (h < -obstacle_min_m)] = FLOOR if below_is_floor else BELOW
    cls[valid & (np.abs(h) < obstacle_min_m)] = FLOOR
    cls[valid & (h >= obstacle_min_m) & (h <= robot_height_m)] = OBSTACLE
    cls[valid & (h > robot_height_m)] = ABOVE
    return {"classes": cls, "height": h, "points_robot": pr, "T_world_robot": T_world_robot, "T_robot_cam": T_robot_cam}


@dataclass(frozen=True)
class Grid:
    """Top-down grid in the robot frame: rows along x (forward, from 0), columns along y
    (left to right, i.e. from +side to -side, like an image seen from above)."""

    res: float = 0.02
    forward: float = 10.0
    side: float = 6.0

    @property
    def shape(self) -> tuple:
        return int(round(self.forward / self.res)), int(round(2 * self.side / self.res))

    def cell_of(self, xy: np.ndarray) -> np.ndarray:
        """Robot-frame (x, y) -> integer (row, col); out-of-grid (or non-finite) points are
        returned as -1."""
        xy = np.asarray(xy, dtype=np.float64)
        finite = np.atleast_1d(np.isfinite(xy).all(-1))
        xy0 = np.where(np.isfinite(xy), xy, 0.0)
        r = np.atleast_1d(np.floor(xy0[..., 0] / self.res).astype(np.int64))
        c = np.atleast_1d(np.floor((self.side - xy0[..., 1]) / self.res).astype(np.int64))
        R, C = self.shape
        bad = ~((r >= 0) & (r < R) & (c >= 0) & (c < C) & finite)
        r[bad], c[bad] = -1, -1
        return np.stack([r, c], -1).reshape(xy.shape[:-1] + (2,))

    def centres(self) -> np.ndarray:
        """Robot-frame (x, y) of every cell centre, (R, C, 2)."""
        R, C = self.shape
        r, c = np.mgrid[0:R, 0:C].astype(np.float64)
        return np.stack([(r + 0.5) * self.res, self.side - (c + 0.5) * self.res], -1)


def obstacle_counts(points_robot, classes, grid: Grid) -> np.ndarray:
    """Number of obstacle pixels whose 3D point falls in each cell (their footprint)."""
    pts = points_robot[classes == OBSTACLE][:, :2]
    rc = grid.cell_of(pts)
    rc = rc[rc[:, 0] >= 0]
    out = np.zeros(grid.shape, np.int32)
    np.add.at(out, (rc[:, 0], rc[:, 1]), 1)
    return out


def visible_floor(classes, depth, K, T_robot_cam, grid: Grid, occlusion_tol_m: float = 0.05,
                  sees_floor=None) -> np.ndarray:
    """Cells whose centre, on the floor, is seen: it projects into the image onto a FLOOR pixel
    whose depth is not nearer than the cell itself by more than ``occlusion_tol_m``. (The class
    alone is not enough: the bottom few cm of an obstacle are classed as floor and would
    otherwise make floor behind them look visible.) Depth noise can hide a visible cell, but
    cannot make a hidden one look visible.

    ``sees_floor`` (optional, bool per pixel): pixels known by other means to see the floor
    (e.g. depth noise overruled by a 3D map); they count as floor without the depth test."""
    K = np.asarray(K, dtype=np.float64)
    H, W = classes.shape
    ctr = grid.centres()
    p = np.concatenate([ctr, np.zeros(ctr.shape[:2] + (1,))], -1)
    pc = transform(p, np.linalg.inv(T_robot_cam))
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(K[0, 0] * pc[..., 0] / z + K[0, 2])
        v = np.round(K[1, 1] * pc[..., 1] / z + K[1, 2])
    inside = (z > 1e-6) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui, vi = u[inside].astype(np.int64), v[inside].astype(np.int64)
    out = np.zeros(grid.shape, bool)
    seen = (classes[vi, ui] == FLOOR) & (depth[vi, ui] >= z[inside] - occlusion_tol_m)
    if sees_floor is not None:
        seen |= sees_floor[vi, ui]
    out[inside] = seen
    return out


def ray_floor_points(points_robot: np.ndarray, cam_height: float) -> np.ndarray:
    """For robot-frame points on camera rays (camera at (0, 0, cam_height)), where each ray
    meets the floor z = 0 (NaN if it points upwards)."""
    cam = np.array([0.0, 0.0, cam_height])
    d = points_robot - cam
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < 0, -cam_height / d[..., 2], np.nan)
    return cam + d * t[..., None]


def overrule_obstacle_noise(px: dict, obstacle: np.ndarray, grid: Grid, cam_height: float,
                            margin_m: float = 0.04, n_steps: int = 64, batch: int = 32768) -> np.ndarray:
    """Pixels that see the floor according to a trusted obstacle map, whatever the depth says:
    the depth point lies in a free cell (at least ``margin_m`` from occupied cells) and so does
    every point of the ray from it down to the floor. Covers depth noise that makes floor read as
    an obstacle (OBSTACLE pixels), and FLOOR pixels that fail the depth-based occlusion test only
    because a small height error is a large depth error at a shallow angle. Points above the
    robot height (ABOVE) are never overruled: the map does not cover them. Returns a bool mask
    per pixel. Pixels are processed ``batch`` at a time (memory only; the result is the same)."""
    from scipy.ndimage import binary_dilation
    cls, pr = px["classes"], px["points_robot"]
    cand = (cls == OBSTACLE) | (cls == FLOOR)
    out = np.zeros(cls.shape, bool)
    if not cand.any():
        return out
    k = max(1, int(round(margin_m / grid.res)))
    blocked = binary_dilation(obstacle, iterations=k)
    t = np.linspace(0.0, 1.0, n_steps)
    pts = pr[cand]
    free = np.zeros(len(pts), bool)
    for i in range(0, len(pts), batch):
        p = pts[i:i + batch]
        f = ray_floor_points(p, cam_height)
        seg = p[:, None, :2] + (f[:, None, :2] - p[:, None, :2]) * t[None, :, None]  # (n, n_steps, 2)
        rc = grid.cell_of(seg)
        inside = (rc[..., 0] >= 0).all(1) & np.isfinite(f[:, 0])
        ok = np.zeros(len(p), bool)
        ok[inside] = ~blocked[rc[inside][..., 0], rc[inside][..., 1]].any(1)
        free[i:i + batch] = ok
    out[cand] = free
    return out


def clearance(obstacle: np.ndarray, grid: Grid) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest obstacle cell (inf if none)."""
    from scipy.ndimage import distance_transform_edt
    if not obstacle.any():
        return np.full(obstacle.shape, np.inf)
    return distance_transform_edt(~obstacle) * grid.res
