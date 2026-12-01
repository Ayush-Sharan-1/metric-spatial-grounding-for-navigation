"""On-disk format: run folders, view folders, depth encoding, instructions (Phase 0 minimum).

A run folder holds view folders and ``instructions.jsonl``. A view folder holds:

- ``rgb.png``: uint8 RGB.
- ``depth.png``: uint16 z-depth (distance along the optical axis) in 1 mm steps, 0 = invalid.
  Covers 1 mm to 65.535 m.
- ``sem.png`` (optional): uint16 id per pixel. InteriorGS has no per-pixel labels, so its
  views have none.
- ``meta.json``: camera intrinsics (OpenCV convention, pixel centres at integers) and pose.

Instruction records (one JSON object per line) are documented in ``docs/DECISIONS.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

FORMAT_VERSION = 1
DEPTH_SCALE = 1000  # depth.png units per metre (1 mm steps)
FRAME = "opencv (x right, y down, z forward)"


# ------------------------------------------------------------------------------- depth I/O


def encode_depth(depth_m) -> np.ndarray:
    """Metres -> uint16 in 1 mm steps. Invalid (non-finite, <= 0, beyond 65.535 m) becomes 0."""
    d = np.asarray(depth_m, dtype=np.float64)
    q = np.round(np.where(np.isfinite(d), d, 0.0) * DEPTH_SCALE)
    q = np.where((q > 0) & (q <= 65535), q, 0)
    return q.astype(np.uint16)


def decode_depth(png) -> np.ndarray:
    """uint16 -> metres (float64). Invalid pixels are 0."""
    return np.asarray(png, dtype=np.float64) / DEPTH_SCALE


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole K with square pixels and the principal point at the image centre, in the OpenCV
    pixel-centre convention (pixel (0, 0) is centred at 0, so cx = (W - 1) / 2).

    The InteriorGS renderer (``msg_data.interiorgs.render``) uses the same convention.
    """
    f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------------------ view I/O


def read_png(path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im)


def write_view(view_dir, rgb, depth_m, meta: dict, sem=None) -> None:
    view_dir = Path(view_dir)
    view_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3]).save(view_dir / "rgb.png")
    Image.fromarray(encode_depth(depth_m)).save(view_dir / "depth.png")
    if sem is not None:
        sem = np.asarray(sem)
        if sem.max(initial=0) > 65535:
            raise ValueError(f"id {sem.max()} does not fit in uint16")
        Image.fromarray(sem.astype(np.uint16)).save(view_dir / "sem.png")
    meta = dict(meta, format_version=FORMAT_VERSION, frame=FRAME, depth_scale=DEPTH_SCALE)
    (view_dir / "meta.json").write_text(json.dumps(meta, indent=1))


def read_meta(view_dir) -> dict:
    return json.loads((Path(view_dir) / "meta.json").read_text())


def read_depth(view_dir) -> np.ndarray:
    return decode_depth(read_png(Path(view_dir) / "depth.png"))


# ---------------------------------------------------------------------------- instructions


def read_jsonl(path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_instructions(run_dir, split: str | None = None) -> list:
    """Instruction records of a run, optionally only those of one split."""
    rows = read_jsonl(Path(run_dir) / "instructions.jsonl")
    return rows if split is None else [r for r in rows if r.get("split") == split]


def load_measure(run_dir, split: str | None = None) -> list:
    """Measuring questions of a run (``<run>/measure.jsonl``, ``scripts/make_measure.py``),
    optionally only one split; empty if the file does not exist."""
    path = Path(run_dir) / "measure.jsonl"
    if not path.exists():
        return []
    rows = read_jsonl(path)
    return rows if split is None else [r for r in rows if r.get("split") == split]



def attach_reasoning(run_dir, instructions: list, filename: str) -> list:
    """Phase 4: copies of the waypoint instructions with their reasoning trace
    (``<run>/<filename>``, ``scripts/make_reasoning.py`` / ``name_obstacles.py``) under
    ``"reasoning"``; other instructions unchanged. A waypoint instruction without a trace is an
    error (the traces must cover the run)."""
    traces = {t["id"]: t for t in read_jsonl(Path(run_dir) / filename)}
    out = []
    for r in instructions:
        if r.get("kind", "waypoint") == "waypoint":
            if r["id"] not in traces:
                raise KeyError(f"no reasoning trace for {r['id']} in {filename}")
            r = dict(r, reasoning=traces[r["id"]])
        out.append(r)
    return out
