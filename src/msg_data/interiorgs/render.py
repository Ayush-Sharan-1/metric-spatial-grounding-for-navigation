"""Gaussian-splat renderer in plain PyTorch (no compiled extension).

Standard 3DGS rasterisation: EWA projection with a 0.3 px low-pass, view-dependent colour from
spherical harmonics (degree from the data), front-to-back alpha compositing per 16x16 tile
(alpha capped at 0.99, contributions below 1/255 dropped). About 1.5 s per 640x480 view on the
laptop RTX 5070 Ti. Outputs:

- ``rgb`` (H, W, 3) in [0, 1];
- ``depth_median``: z-depth of the Gaussian at which transmittance first drops below 0.5
  (NaN if it never does). Closer to the true surface than the expected depth: on floors and
  walls, typical error 3-5 cm at 1-6 m against 5-8 cm (InteriorGS survey, 19 scenes);
- ``depth_expected``: sum(w z) / sum(w);
- ``alpha``: accumulated opacity.

Both depths are built from Gaussian-centre depths, not ray-surface intersections, so a
surface made of Gaussians of size s reads up to a few s off, biased towards the camera for the
median (``tests/test_interiorgs.py``: -7 to -9 mm with 4 mm Gaussians; real InteriorGS floor
Gaussians have a median size of about 3 cm).

Pixel centres are at integer coordinates (OpenCV), matching ``msg_data.dataset``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

TILE = 16
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435)
SH_C0 = 0.28209479177387814


def to_device(gaussians: dict, device) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in gaussians.items()}


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)


def eval_sh(sh: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Colour from SH coefficients ``sh`` (N, K, 3) for unit view directions ``d`` (N, 3)."""
    deg = int(round(math.sqrt(sh.shape[1]))) - 1
    r = SH_C0 * sh[:, 0]
    if deg >= 1:
        x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
        r = r - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
        if deg >= 2:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            r = (r + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5] + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6]
                 + SH_C2[3] * xz * sh[:, 7] + SH_C2[4] * (xx - yy) * sh[:, 8])
            if deg >= 3:
                r = (r + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9] + SH_C3[1] * xy * z * sh[:, 10]
                     + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11] + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                     + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13] + SH_C3[5] * z * (xx - yy) * sh[:, 14]
                     + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return (r + 0.5).clamp_min(0.0)


@torch.no_grad()
def render(g: dict, R_cw, C, K, width: int, height: int, chunk: int = 4096, near: float = 0.05) -> dict:
    """Render Gaussians ``g`` (tensors from ``to_device(splat.decode(...))``) from a camera with
    world->camera rotation ``R_cw`` (OpenCV axes), centre ``C`` (world) and intrinsics ``K``.
    Width and height must be multiples of 16."""
    if width % TILE or height % TILE:
        raise ValueError(f"image size must be a multiple of {TILE}")
    dev = g["xyz"].device
    R = torch.as_tensor(np.asarray(R_cw), dtype=torch.float32, device=dev)
    Ct = torch.as_tensor(np.asarray(C), dtype=torch.float32, device=dev)
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    pc = (g["xyz"] - Ct) @ R.T
    idx = (pc[:, 2] > near).nonzero().squeeze(1)
    pc = pc[idx]
    z = pc[:, 2]
    lim_x, lim_y = 1.3 * (width / 2) / fx, 1.3 * (height / 2) / fy
    tx = (pc[:, 0] / z).clamp(-lim_x, lim_x) * z
    ty = (pc[:, 1] / z).clamp(-lim_y, lim_y) * z
    u, v = fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy
    J = torch.zeros(len(idx), 2, 3, device=dev)
    J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * tx / (z * z)
    J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * ty / (z * z)
    M = quat_to_rotmat(g["quat"][idx]) * g["scale"][idx][:, None, :]
    T = J @ R
    cov2 = T @ (M @ M.transpose(1, 2)) @ T.transpose(1, 2)
    a, b, c = cov2[:, 0, 0] + 0.3, cov2[:, 0, 1], cov2[:, 1, 1] + 0.3
    det = a * c - b * b
    mid = 0.5 * (a + c)
    radius = torch.ceil(3 * torch.sqrt(mid + torch.sqrt((mid * mid - det).clamp_min(0.1))))
    opacity = g["opacity"][idx]
    keep = ((det > 0) & (u + radius >= 0) & (u - radius < width) & (v + radius >= 0) & (v - radius < height)
            & (opacity >= 1 / 255)).nonzero().squeeze(1)
    u, v, z, radius, opacity = u[keep], v[keep], z[keep], radius[keep], opacity[keep]
    conic = torch.stack([c, -b, a], 1)[keep] / det[keep, None]
    gid = idx[keep]
    dirs = g["xyz"][gid] - Ct
    colour = eval_sh(g["sh"][gid], dirs / dirs.norm(dim=1, keepdim=True))

    # (Gaussian, tile) pairs sorted by tile, then depth.
    ntx, nty = width // TILE, height // TILE
    x0 = ((u - radius) / TILE).floor().clamp(0, ntx - 1).long()
    x1 = ((u + radius) / TILE).floor().clamp(0, ntx - 1).long()
    y0 = ((v - radius) / TILE).floor().clamp(0, nty - 1).long()
    y1 = ((v + radius) / TILE).floor().clamp(0, nty - 1).long()
    nx = x1 - x0 + 1
    count = nx * (y1 - y0 + 1)
    n = len(u)
    rank = torch.empty(n, dtype=torch.long, device=dev)
    rank[torch.argsort(z)] = torch.arange(n, device=dev)
    owner = torch.repeat_interleave(torch.arange(n, device=dev), count)
    local = torch.arange(len(owner), device=dev) - (torch.cumsum(count, 0) - count)[owner]
    tile_id = (y0[owner] + local // nx[owner]) * ntx + x0[owner] + local % nx[owner]
    key, perm = torch.sort(tile_id * max(n, 1) + rank[owner])
    owner = owner[perm]
    bounds = torch.searchsorted(key // max(n, 1), torch.arange(ntx * nty + 1, device=dev)).tolist()

    py, px = torch.meshgrid(torch.arange(TILE, device=dev, dtype=torch.float32),
                            torch.arange(TILE, device=dev, dtype=torch.float32), indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1)
    P = TILE * TILE
    out_rgb = torch.zeros(height, width, 3, device=dev)
    out_wz = torch.zeros(height, width, device=dev)
    out_med = torch.full((height, width), float("nan"), device=dev)
    out_alpha = torch.zeros(height, width, device=dev)
    for t in range(ntx * nty):
        s, e = bounds[t], bounds[t + 1]
        if s == e:
            continue
        ty_, tx_ = divmod(t, ntx)
        X, Y = px + tx_ * TILE, py + ty_ * TILE
        trans = torch.ones(P, device=dev)
        col = torch.zeros(P, 3, device=dev)
        wz = torch.zeros(P, device=dev)
        med = torch.full((P,), float("nan"), device=dev)
        for k in range(s, e, chunk):
            gi = owner[k:min(e, k + chunk)]
            dx, dy = X[None] - u[gi, None], Y[None] - v[gi, None]
            cn = conic[gi]
            power = -0.5 * (cn[:, 0:1] * dx * dx + cn[:, 2:3] * dy * dy) - cn[:, 1:2] * dx * dy
            al = (opacity[gi, None] * torch.exp(power)).clamp_max(0.99)
            al = torch.where((power > 0) | (al < 1 / 255), torch.zeros_like(al), al)
            t_in = trans[None] * torch.cumprod(torch.cat([torch.ones(1, P, device=dev), 1 - al[:-1]]), 0)
            w = al * t_in
            col += w.T @ colour[gi]
            wz += (w * z[gi, None]).sum(0)
            t_out = t_in * (1 - al)
            cross = (t_out < 0.5) & torch.isnan(med)[None]
            any_cross = cross.any(0)
            first = cross.float().argmax(0)
            med = torch.where(any_cross, z[gi][first], med)
            trans = t_out[-1]
            if bool((trans < 1e-4).all()):
                break
        sl = (slice(ty_ * TILE, (ty_ + 1) * TILE), slice(tx_ * TILE, (tx_ + 1) * TILE))
        out_rgb[sl] = col.view(TILE, TILE, 3)
        out_wz[sl] = wz.view(TILE, TILE)
        out_med[sl] = med.view(TILE, TILE)
        out_alpha[sl] = (1 - trans).view(TILE, TILE)
    expected = torch.where(out_alpha > 1e-6, out_wz / out_alpha.clamp_min(1e-6), torch.full_like(out_wz, float("nan")))
    return {"rgb": out_rgb.clamp(0, 1).cpu().numpy(), "depth_median": out_med.cpu().numpy(),
            "depth_expected": expected.cpu().numpy(), "alpha": out_alpha.cpu().numpy()}
