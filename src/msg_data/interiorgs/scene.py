"""InteriorGS scenes: floor plan, occupancy map, labels, camera placement, exact structure depth.

World frame (dataset convention): right-handed, z up, metres, floor at z = 0. Checked on 9
views of 5 scenes: rendered floor at z = 0 within +-1 cm.

Files per scene (``<root>/<scene_id>/``): ``3dgs_compressed.ply`` (see ``splat.py``),
``labels.json`` (object instances with 8-corner 3D boxes; floor/wall/ceiling have no box),
``occupancy.png`` + ``occupancy.json`` (top-down map of the 0.1-1.0 m height band at 5 cm per
pixel: 255 free, 0 occupied, 127 unknown), ``structure.json`` (rooms, walls, holes).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ID = "spatialverse/InteriorGS"
INTERIORGS_ROOT = Path(os.environ.get("INTERIORGS_ROOT", Path.home() / "datasets" / "interiorgs"))
OCC_FREE, OCC_OCCUPIED, OCC_UNKNOWN = 255, 0, 127


def points_in_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised over points. ``xy`` (N, 2), ``poly`` (M, 2)."""
    x, y = xy[:, 0][:, None], xy[:, 1][:, None]
    x1, y1 = poly[:, 0][None], poly[:, 1][None]
    x2, y2 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return (cross.sum(1) % 2) == 1


def segment_crosses(a, b, segments) -> bool:
    """Whether the 2D segment a-b properly crosses any of ``segments`` ((p0, p1, ...) tuples)."""
    if not segments:
        return False
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    p0 = np.array([s[0][:2] for s in segments], dtype=np.float64)
    p1 = np.array([s[1][:2] for s in segments], dtype=np.float64)

    def side(o, q, r):  # sign of the cross product (q - o) x (r - o)
        return np.sign((q[..., 0] - o[..., 0]) * (r[..., 1] - o[..., 1]) - (q[..., 1] - o[..., 1]) * (r[..., 0] - o[..., 0]))

    return bool(((side(a, b, p0) * side(a, b, p1) < 0) & (side(p0, p1, a) * side(p0, p1, b) < 0)).any())


@dataclass
class Scene:
    scene_id: str
    root: Path = INTERIORGS_ROOT

    @property
    def dir(self) -> Path:
        return Path(self.root) / self.scene_id

    @property
    def ply(self) -> Path:
        return self.dir / "3dgs_compressed.ply"

    @cached_property
    def occupancy_meta(self) -> dict:
        return json.loads((self.dir / "occupancy.json").read_text())

    @cached_property
    def occupancy(self) -> np.ndarray:
        with Image.open(self.dir / "occupancy.png") as im:
            return np.array(im)

    @cached_property
    def structure(self) -> dict:
        return json.loads((self.dir / "structure.json").read_text())

    @cached_property
    def labels(self) -> list:
        return json.loads((self.dir / "labels.json").read_text())

    # ------------------------------------------------------------- occupancy pixel <-> world
    # As in the dataset's visualize_meta.py: column runs along -x from ``upper.x``, row along +y
    # from ``lower.y``.

    def world_to_pixel(self, xy) -> np.ndarray:
        """World (x, y) -> occupancy (row, col), float."""
        o, xy = self.occupancy_meta, np.asarray(xy, dtype=np.float64)
        return np.stack([(xy[..., 1] - o["lower"][1]) / o["scale"], (o["upper"][0] - xy[..., 0]) / o["scale"]], -1)

    def pixel_to_world(self, rc) -> np.ndarray:
        """Occupancy (row, col) -> world (x, y)."""
        o, rc = self.occupancy_meta, np.asarray(rc, dtype=np.float64)
        return np.stack([o["upper"][0] - rc[..., 1] * o["scale"], o["lower"][1] + rc[..., 0] * o["scale"]], -1)

    # ------------------------------------------------------------------------ floor plan

    def room_polygons(self) -> list:
        return [np.asarray(r["profile"], dtype=np.float64)[:, :2] for r in self.structure["rooms"]]

    def wall_segments(self) -> list:
        """(p0, p1, thickness, height) per straight piece; curved walls are stored as polylines."""
        out = []
        for w in self.structure["walls"]:
            pts = np.asarray(w["location"], dtype=np.float64)
            for a, b in zip(pts[:-1], pts[1:]):
                if np.linalg.norm(b - a) > 1e-3:
                    out.append((a, b, float(w["thickness"]), float(w["height"])))
        return out

    def room_index(self, xy) -> int:
        """Index of the first room outline holding world (x, y), -1 if none."""
        q = np.asarray(xy, dtype=np.float64).reshape(1, 2)
        for i, poly in enumerate(self.room_polygons()):
            if points_in_polygon(q, poly)[0]:
                return i
        return -1

    def wall_flag(self, seen, spot, step_back_m: float = 0.1) -> str | None:
        """Why a spot judged seen by the floor trace from the seen surface (``seen``) to it may be
        behind a wall rather than under what the camera sees (world x, y). The trace starts
        ``step_back_m`` in front of the seen surface (a wall face lies on the room outline):
        - "trace crosses a wall": it crosses a wall's centre line;
        - "trace ends in another room": the spot is in a different room;
        - "spot outside the rooms": the spot is in no room.
        None if none of these, or if the spot is inside a wall's thickness (plus 5 cm)."""
        seen, spot = np.asarray(seen, dtype=np.float64), np.asarray(spot, dtype=np.float64)
        d = spot - seen
        a = seen - step_back_m * d / max(float(np.linalg.norm(d)), 1e-9)
        walls = self.wall_segments()
        for p0, p1, thick, _ in walls:
            e = p1[:2] - p0[:2]
            t = np.clip(np.dot(spot - p0[:2], e) / np.dot(e, e), 0.0, 1.0)
            if np.linalg.norm(spot - (p0[:2] + t * e)) <= thick / 2 + 0.05:
                return None  # the spot is inside a wall's thickness: the wall is what is seen
        if segment_crosses(a, spot, walls):
            return "trace crosses a wall"
        rb = self.room_index(spot)
        if rb < 0:
            return "spot outside the rooms"
        ra = self.room_index(a)
        if ra >= 0 and ra != rb:
            return "trace ends in another room"
        return None

    def hole_boxes(self, margin: float = 0.05) -> list:
        """Axis-aligned (lo, hi) boxes around doors, windows and openings, grown by half the
        hole thickness plus ``margin`` horizontally (and 3 cm vertically)."""
        out = []
        for h in self.structure.get("holes", []):
            p = np.asarray(h["profile"], dtype=np.float64)
            e = np.array([h["thickness"] / 2 + margin, h["thickness"] / 2 + margin, 0.03])
            out.append((p.min(0) - e, p.max(0) + e))
        return out

    # --------------------------------------------------------------------- free space

    @cached_property
    def inside_rooms(self) -> np.ndarray:
        """Occupancy-grid mask of cells inside any room outline. Needed because the occupancy
        map also marks empty ground outside the building as free."""
        rr, cc = np.mgrid[0:self.occupancy.shape[0], 0:self.occupancy.shape[1]]
        xy = self.pixel_to_world(np.stack([rr.ravel(), cc.ravel()], 1))
        m = np.zeros(len(xy), bool)
        for poly in self.room_polygons():
            m |= points_in_polygon(xy, poly)
        return m.reshape(self.occupancy.shape)

    @cached_property
    def free(self) -> np.ndarray:
        return (self.occupancy == OCC_FREE) & self.inside_rooms

    @cached_property
    def clearance(self) -> np.ndarray:
        """Distance (m) from each free cell to the nearest non-free cell."""
        from scipy.ndimage import distance_transform_edt
        return distance_transform_edt(self.free) * self.occupancy_meta["scale"]

    def free_run(self, xy, yaw: float, max_m: float = 15.0) -> float:
        """Length of free space from ``xy`` along heading ``yaw`` (radians, from +x towards +y)."""
        s = self.occupancy_meta["scale"]
        steps = np.arange(1, int(max_m / s) + 1) * s
        pts = np.asarray(xy, dtype=np.float64)[None] + steps[:, None] * np.array([math.cos(yaw), math.sin(yaw)])[None]
        rc = np.round(self.world_to_pixel(pts)).astype(int)
        H, W = self.free.shape
        ok = (rc[:, 0] >= 0) & (rc[:, 0] < H) & (rc[:, 1] >= 0) & (rc[:, 1] < W)
        ok[ok] = self.free[rc[ok, 0], rc[ok, 1]]
        bad = np.flatnonzero(~ok)
        return float(steps[bad[0]] - s) if len(bad) else float(max_m)

    def sample_spots(self, n: int, rng: np.random.Generator, clearance_m: float = 0.5,
                     min_spacing_m: float = 1.0, n_yaws: int = 72) -> list:
        """Up to ``n`` camera spots: free cells inside rooms with at least ``clearance_m`` to the
        nearest obstacle, at least ``min_spacing_m`` apart. Each comes with the heading of the
        longest free line of sight (random headings face a wall at close range ~40% of the
        time). Returns ``[(xy, yaw, free_run_m)]``."""
        rows, cols = np.nonzero(self.clearance >= clearance_m)
        yaws = np.linspace(0, 2 * np.pi, n_yaws, endpoint=False)
        out = []
        for i in rng.permutation(len(rows)):
            xy = self.pixel_to_world(np.array([rows[i], cols[i]]))
            if any(np.hypot(*(xy - p)) < min_spacing_m for p, _, _ in out):
                continue
            runs = [self.free_run(xy, y) for y in yaws]
            k = int(np.argmax(runs))
            out.append((xy, float(yaws[k]), float(runs[k])))
            if len(out) == n:
                break
        return out


# ---------------------------------------------------------------------------------- camera


def look_rotation(yaw: float, pitch: float) -> np.ndarray:
    """World -> OpenCV camera rotation (rows: x right, y down, z forward) for a camera heading
    ``yaw`` (from +x towards +y) and tilted by ``pitch`` (negative looks down), no roll."""
    f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(f, r), f])


def camera_rays(K, width: int, height: int, R_cw: np.ndarray) -> np.ndarray:
    """World-frame ray per pixel, scaled so that the ray parameter equals z-depth. (H, W, 3)."""
    v, u = np.mgrid[0:height, 0:width].astype(np.float64)
    K = np.asarray(K, dtype=np.float64)
    rc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    return rc @ R_cw  # R_cw^T applied to row vectors


def structure_depth(scene: Scene, K, width: int, height: int, R_cw: np.ndarray, C: np.ndarray) -> dict:
    """Exact z-depth of the first floor (z = 0) or wall surface along each pixel ray, from the
    floor plan. Ignores furniture and anything else not in ``structure.json``.

    Returns ``depth`` (inf where no floor/wall is hit), ``kind`` (0 floor, 1 wall, -1 none),
    ``in_hole`` (the wall hit lies in a door/window/opening box) and ``floor_depth`` (the
    floor-plane depth, also behind walls)."""
    d = camera_rays(K, width, height, R_cw).reshape(-1, 3)
    C = np.asarray(C, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = np.where(d[:, 2] < -1e-9, -C[2] / d[:, 2], np.inf)
    t_wall = np.full(len(d), np.inf)
    for p0, p1, th, h in scene.wall_segments():
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        n = np.array([-u[1], u[0]])
        o = np.array([(C[:2] - p0) @ u, (C[:2] - p0) @ n, C[2]])
        dl = np.stack([d[:, :2] @ u, d[:, :2] @ n, d[:, 2]], 1)
        dl = np.where(np.abs(dl) < 1e-12, 1e-12, dl)
        t1 = (np.array([0.0, -th / 2, 0.0]) - o) / dl
        t2 = (np.array([L, th / 2, h]) - o) / dl
        tmin = np.minimum(t1, t2).max(1)
        tmax = np.maximum(t1, t2).min(1)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t_wall)
        t_wall[hit] = tmin[hit]
    depth = np.minimum(t_floor, t_wall)
    kind = np.where(np.isinf(depth), -1, np.where(t_wall < t_floor, 1, 0))
    P = C + d * np.where(np.isfinite(t_wall), t_wall, 0.0)[:, None]
    in_hole = np.zeros(len(d), bool)
    for lo, hi in scene.hole_boxes():
        in_hole |= np.all((P >= lo) & (P <= hi), 1)
    in_hole &= kind == 1
    shape = (height, width)
    return {"depth": depth.reshape(shape), "kind": kind.reshape(shape), "in_hole": in_hole.reshape(shape),
            "floor_depth": t_floor.reshape(shape)}
