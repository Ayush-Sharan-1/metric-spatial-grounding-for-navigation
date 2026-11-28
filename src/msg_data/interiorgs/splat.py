"""Decoder for InteriorGS's ``3dgs_compressed.ply`` (SuperSplat / splat-transform format).

Layout: an element ``chunk`` (one per 256 Gaussians) holding min/max of position, log-scale
and colour; an element ``vertex`` with four packed uint32 per Gaussian; an element ``sh`` with
the 45 higher spherical-harmonics coefficients as uint8.

- position: 11/10/11 bits, interpolated between the chunk's min and max.
- rotation: "smallest three": 2 bits for the index of the largest component, 3 x 10 bits for
  the others in [-1/sqrt2, 1/sqrt2]. The four slots are in the order (w, x, y, z). Checked
  visually: reading them as (x, y, z, w) renders spiky, smeared surfaces.
- scale: 11/10/11 bits of log-scale between chunk min and max.
- colour: 8 bits each of r, g, b (the DC term as a colour, 0.5 + C0 * f_dc, between chunk min
  and max) and opacity (already through the sigmoid).
- sh: uint8 n -> (n / 256 with 0 and 255 mapped to 0 and 1, centred), times 8; channel-major
  (all 15 red coefficients, then green, then blue), as in the original 3DGS PLY.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
CHUNK = 256
_TYPES = {"float": "<f4", "uint": "<u4", "uchar": "u1"}


def read_ply_elements(path) -> dict:
    """Binary little-endian PLY -> {element name: structured numpy array}."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    lines = raw[:end].decode("ascii").splitlines()
    if lines[0] != "ply" or lines[1] != "format binary_little_endian 1.0":
        raise ValueError(f"{path}: not a binary little-endian PLY")
    elements = []
    for line in lines:
        t = line.split()
        if t[0] == "element":
            elements.append((t[1], int(t[2]), []))
        elif t[0] == "property":
            elements[-1][2].append((t[2], _TYPES[t[1]]))
    out, off = {}, end
    for name, n, props in elements:
        dt = np.dtype(props)
        out[name] = np.frombuffer(raw, dtype=dt, count=n, offset=off)
        off += n * dt.itemsize
    if off != len(raw):
        raise ValueError(f"{path}: {len(raw) - off} trailing bytes")
    return out


def _unorm(v: np.ndarray, shift: int, bits: int) -> np.ndarray:
    return ((v >> shift) & ((1 << bits) - 1)).astype(np.float32) / ((1 << bits) - 1)


def unpack_rotation(packed: np.ndarray) -> np.ndarray:
    """Packed uint32 -> unit quaternions (w, x, y, z)."""
    packed = packed.astype(np.uint32)
    norm = 1.0 / (math.sqrt(2) * 0.5)
    rest = [(_unorm(packed, s, 10) - 0.5) * norm for s in (20, 10, 0)]
    largest = np.sqrt(np.clip(1.0 - (rest[0] ** 2 + rest[1] ** 2 + rest[2] ** 2), 0.0, None))
    which = packed >> 30
    q = np.zeros((len(packed), 4), np.float32)
    for k in range(4):
        sel = which == k
        comps = [r[sel] for r in rest]
        q[sel] = np.stack(comps[:k] + [largest[sel]] + comps[k:], 1)
    return q


def decode(path) -> dict:
    """Gaussians as float32 arrays: ``xyz`` (N, 3) metres, ``scale`` (N, 3) metres, ``quat``
    (N, 4) w-x-y-z, ``opacity`` (N,), ``sh`` (N, 16, 3) degree-3 coefficients."""
    e = read_ply_elements(path)
    ch, vx = e["chunk"], e["vertex"]
    n = len(vx)
    if len(ch) != -(-n // CHUNK):
        raise ValueError(f"{path}: {len(ch)} chunks for {n} Gaussians")
    c = np.arange(n) // CHUNK

    def lerp(lo, hi, t):
        return ch[lo][c] + (ch[hi][c] - ch[lo][c]) * t

    pp, ps, pc = (vx[k].astype(np.uint32) for k in ("packed_position", "packed_scale", "packed_color"))
    xyz = np.stack([lerp("min_x", "max_x", _unorm(pp, 21, 11)), lerp("min_y", "max_y", _unorm(pp, 11, 10)),
                    lerp("min_z", "max_z", _unorm(pp, 0, 11))], 1)
    log_scale = np.stack([lerp("min_scale_x", "max_scale_x", _unorm(ps, 21, 11)),
                          lerp("min_scale_y", "max_scale_y", _unorm(ps, 11, 10)),
                          lerp("min_scale_z", "max_scale_z", _unorm(ps, 0, 11))], 1)
    colour = np.stack([lerp("min_r", "max_r", _unorm(pc, 24, 8)), lerp("min_g", "max_g", _unorm(pc, 16, 8)),
                       lerp("min_b", "max_b", _unorm(pc, 8, 8))], 1)
    sh_dc = (colour - 0.5) / SH_C0
    if "sh" in e:
        sh = e["sh"]
        k = len(sh.dtype.names)
        rest = np.stack([sh[f"f_rest_{i}"] for i in range(k)], 1).astype(np.float32)
        rest = np.where(rest == 0, 0.0, np.where(rest == 255, 1.0, (rest + 0.5) / 256.0))
        rest = ((rest - 0.5) * 8.0).reshape(n, 3, k // 3).transpose(0, 2, 1)
    else:
        rest = np.zeros((n, 15, 3), np.float32)
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)  # noqa: E731
    return {"xyz": f32(xyz), "scale": f32(np.exp(log_scale)), "quat": f32(unpack_rotation(vx["packed_rotation"])),
            "opacity": f32(_unorm(pc, 0, 8)), "sh": f32(np.concatenate([sh_dc[:, None, :], rest], 1))}
