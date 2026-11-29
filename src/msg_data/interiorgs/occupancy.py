"""Top-down obstacle occupancy of an InteriorGS scene from its Gaussian splats (3D, not from a
rendered view): no view-dependent depth noise, no shiny-floor reflections (they lie below the
floor), and undersides of tables and seats are included.

A Gaussian takes part if its vertical extent, centre +- ``k_sigma`` standard deviations,
overlaps the obstacle band [z_lo, z_hi]; with ``strict_lower`` (default) its centre must also
be at or above z_lo, so the top layer of a carpet (3-4 cm thick, rugs are floor) whose spread
reaches 5 cm does not become an obstacle. It marks the grid cells inside its horizontal
footprint: the ellipse of its x-y marginal at ``k_sigma``, widened by half a cell so small
Gaussians still mark the cell they sit in. Faint (opacity < ``min_opacity``) and huge
(footprint radius > ``max_radius_m``) Gaussians are skipped. A cell is occupied when at least
``min_count`` Gaussians cover it. Footprints therefore extend k * sigma beyond a surface's
edge Gaussians (typically 1 cm, so 2-3 cm): obstacles err slightly large.

World grid: row i <-> y = y0 + (i + 0.5) res, column j <-> x = x0 + (j + 0.5) res (z-up world).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class WorldGrid:
    x0: float
    y0: float
    res: float
    rows: int
    cols: int

    @property
    def shape(self) -> tuple:
        return self.rows, self.cols

    @classmethod
    def around(cls, lo_xy, hi_xy, res: float, pad: float = 0.5) -> "WorldGrid":
        x0, y0 = float(lo_xy[0]) - pad, float(lo_xy[1]) - pad
        return cls(x0, y0, res, int(np.ceil((float(hi_xy[1]) + pad - y0) / res)), int(np.ceil((float(hi_xy[0]) + pad - x0) / res)))

    def cell_of(self, xy) -> np.ndarray:
        """World (x, y) -> (row, col); -1 outside the grid."""
        xy = np.asarray(xy, dtype=np.float64)
        r = np.atleast_1d(np.floor((xy[..., 1] - self.y0) / self.res).astype(np.int64))
        c = np.atleast_1d(np.floor((xy[..., 0] - self.x0) / self.res).astype(np.int64))
        bad = ~((r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols))
        r[bad], c[bad] = -1, -1
        return np.stack([r, c], -1).reshape(xy.shape[:-1] + (2,))

    def sample(self, values: np.ndarray, xy, outside=0):
        """Nearest-cell lookup of a grid array at world points."""
        rc = self.cell_of(xy)
        out = np.full(rc.shape[:-1], outside, dtype=values.dtype)
        ok = rc[..., 0] >= 0
        out[ok] = values[rc[ok][:, 0], rc[ok][:, 1]]
        return out

    def to_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "res": self.res, "rows": self.rows, "cols": self.cols}


def scene_grid(scene, res: float) -> WorldGrid:
    """A grid covering the scene's occupancy map extent."""
    o = scene.occupancy_meta
    return WorldGrid.around(o["lower"][:2], o["upper"][:2], res)


@torch.no_grad()
def splat_coverage(g: dict, grid: WorldGrid, z_lo: float, z_hi: float, k_sigma: float = 2.0, strict_lower: bool = True,
                   min_opacity: float = 0.5, max_radius_m: float = 0.5, device=None, chunk: int = 200_000) -> np.ndarray:
    """Number of band Gaussians covering each cell (int32, grid shape). ``g`` holds numpy arrays
    from ``splat.decode``."""
    from .render import quat_to_rotmat
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xyz = torch.as_tensor(g["xyz"], device=dev)
    R = quat_to_rotmat(torch.as_tensor(g["quat"], device=dev))
    M = R * torch.as_tensor(g["scale"], device=dev)[:, None, :]
    cov = M @ M.transpose(1, 2)
    sz = cov[:, 2, 2].clamp_min(0).sqrt()
    half = grid.res / 2
    a, b, c = cov[:, 0, 0] + half ** 2, cov[:, 0, 1], cov[:, 1, 1] + half ** 2
    rad = k_sigma * torch.sqrt(torch.maximum(a, c))
    low = xyz[:, 2] if strict_lower else xyz[:, 2] + k_sigma * sz
    keep = ((low >= z_lo) & (xyz[:, 2] - k_sigma * sz <= z_hi)
            & (torch.as_tensor(g["opacity"], device=dev) >= min_opacity) & (rad <= max_radius_m))
    idx = keep.nonzero().squeeze(1)
    out = torch.zeros(grid.rows * grid.cols, dtype=torch.int32, device=dev)
    for s in range(0, len(idx), chunk):
        i = idx[s:s + chunk]
        mx, my = xyz[i, 0], xyz[i, 1]
        ai, bi, ci, ri = a[i], b[i], c[i], rad[i]
        det = ai * ci - bi * bi
        c0 = ((mx - ri - grid.x0) / grid.res).floor().clamp(0, grid.cols - 1).long()
        c1 = ((mx + ri - grid.x0) / grid.res).floor().clamp(0, grid.cols - 1).long()
        r0 = ((my - ri - grid.y0) / grid.res).floor().clamp(0, grid.rows - 1).long()
        r1 = ((my + ri - grid.y0) / grid.res).floor().clamp(0, grid.rows - 1).long()
        nc = c1 - c0 + 1
        cnt = nc * (r1 - r0 + 1)
        owner = torch.repeat_interleave(torch.arange(len(i), device=dev), cnt)
        local = torch.arange(len(owner), device=dev) - (torch.cumsum(cnt, 0) - cnt)[owner]
        rr = r0[owner] + local // nc[owner]
        cc = c0[owner] + local % nc[owner]
        dx = grid.x0 + (cc + 0.5) * grid.res - mx[owner]
        dy = grid.y0 + (rr + 0.5) * grid.res - my[owner]
        # Mahalanobis distance with the inverse of [[a, b], [b, c]].
        m2 = (ci[owner] * dx * dx - 2 * bi[owner] * dx * dy + ai[owner] * dy * dy) / det[owner]
        hit = m2 <= k_sigma ** 2
        out.index_add_(0, (rr * grid.cols + cc)[hit], torch.ones(int(hit.sum()), dtype=torch.int32, device=dev))
    return out.view(grid.rows, grid.cols).cpu().numpy()


# ----------------------------------------------------------------------------- scene cache


def occupancy_params(cfg) -> dict:
    """The settings an occupancy cache entry depends on, from a ``data_config.DataCfg``."""
    o, g = cfg.occupancy, cfg.geometry
    return {"band_m": [g.obstacle_min_m, g.robot_height_m], "res_m": o.res_m, "k_sigma": o.k_sigma,
            "min_opacity": o.min_opacity, "min_count": o.min_count, "max_radius_m": o.max_radius_m,
            "strict_lower": o.strict_lower}


def build_scene_occupancy(scene, cfg) -> dict:
    """Occupied cells of a scene in the obstacle band, for a ``data_config.DataCfg``."""
    from .splat import decode
    p = occupancy_params(cfg)
    grid = scene_grid(scene, p["res_m"])
    cov = splat_coverage(decode(scene.ply), grid, p["band_m"][0], p["band_m"][1], k_sigma=p["k_sigma"],
                         strict_lower=p["strict_lower"], min_opacity=p["min_opacity"], max_radius_m=p["max_radius_m"])
    return {"occupied": cov >= p["min_count"], "grid": grid, "params": p}


def save_occupancy(path, occ: dict) -> None:
    import json
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, occupied=np.packbits(occ["occupied"]), shape=np.array(occ["occupied"].shape),
                        grid=json.dumps(occ["grid"].to_dict()), params=json.dumps(occ["params"]))


def load_occupancy(path) -> dict:
    import json
    z = np.load(path)
    shape = tuple(int(v) for v in z["shape"])
    occupied = np.unpackbits(z["occupied"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    return {"occupied": occupied, "grid": WorldGrid(**json.loads(str(z["grid"]))), "params": json.loads(str(z["params"]))}


def to_robot_grid(occ: dict, robot_grid, T_world_robot) -> np.ndarray:
    """Occupied cells of a ``geometry.Grid`` in the robot frame (nearest world cell)."""
    from ..geometry import transform
    ctr = robot_grid.centres()
    p = np.concatenate([ctr, np.zeros(ctr.shape[:2] + (1,))], -1)
    w = transform(p, T_world_robot)
    return occ["grid"].sample(occ["occupied"], w[..., :2], outside=False)
