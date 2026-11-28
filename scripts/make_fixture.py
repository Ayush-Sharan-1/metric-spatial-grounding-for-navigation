"""Render a tiny InteriorGS sample for the model tests (collator, GPU zero-init identity).

    conda run -n msg-nav python scripts/make_fixture.py --out data/fixtures/interiorgs_tiny

Needs the two scenes in $INTERIORGS_ROOT (``scripts/download_interiorgs.py --scenes ...``)
and a CUDA GPU. The instructions are SYNTHETIC (format only, not real labels): each view gets
one waypoint point, one refusal and one distance question with an anchor point. Their
``split`` is "fixture". Real labels come from the Phase 1 pipeline.

Each view must show floor in its bottom-centre patch (checked against the exact floor-plan
depth), and that patch, back-projected through the stored K and T_world_cam, must lie at the
floor height (z = 0), which checks the stored pose.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from msg_data.dataset import read_depth, read_meta, write_jsonl, write_view
from msg_data.interiorgs.capture import CameraSpec, render_view
from msg_data.interiorgs.render import to_device
from msg_data.interiorgs.scene import Scene, structure_depth
from msg_data.interiorgs.splat import decode

REFUSAL_REASONS = ("no_valid_waypoint", "not_visible")


def bottom_patch(cam: CameraSpec):
    return np.mgrid[cam.height - 60: cam.height - 10, cam.width // 2 - 25: cam.width // 2 + 25]


def patch_is_floor(scene, depth, meta, cam) -> bool:
    """The bottom-centre patch hits the floor plane before any wall, and the rendered depth
    agrees with the exact floor depth (no furniture in the way)."""
    K, T = np.asarray(meta["camera"]["K"]), np.asarray(meta["T_world_cam"])
    s = structure_depth(scene, K, cam.width, cam.height, T[:3, :3].T, T[:3, 3])
    v, u = bottom_patch(cam)
    ok = (s["kind"][v, u] == 0) & (np.abs(depth[v, u] - s["depth"][v, u]) < 0.05)
    return ok.mean() > 0.8


def floor_height_mm(view_dir, cam) -> float:
    """Median world z of the bottom-centre patch, from the files on disk (K, T_world_cam,
    depth.png): 0 if the stored pose and intrinsics are right."""
    meta, depth = read_meta(view_dir), read_depth(view_dir)
    K, T = np.asarray(meta["camera"]["K"]), np.asarray(meta["T_world_cam"])
    v, u = bottom_patch(cam)
    d = depth[v, u]
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)[d > 0]
    return float(np.median(pc @ T[:3, :3].T + T[:3, 3], axis=0)[2]) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fixtures/interiorgs_tiny")
    ap.add_argument("--scenes", nargs="+", default=["0014_841007", "0015_840888"])
    ap.add_argument("--views-per-scene", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    cam = CameraSpec()
    rng = np.random.default_rng(args.seed)
    rows = []
    for scene_id in args.scenes:
        scene = Scene(scene_id)
        g = to_device(decode(scene.ply), "cuda")
        k = 0
        for xy, yaw, run in scene.sample_spots(40, rng):
            if k == args.views_per_scene:
                break
            rgb, depth, meta = render_view(scene, g, xy, yaw, cam)
            if not patch_is_floor(scene, depth, meta, cam):
                continue
            view = f"views/{scene_id}_v{k:02d}"
            write_view(out / view, rgb, depth, meta)
            dz = floor_height_mm(out / view, cam)
            print(f"{view}: free line of sight {run:.1f} m; bottom patch at z = {dz:+.1f} mm (floor is 0)")
            if abs(dz) > 30:
                raise RuntimeError(f"{view}: floor back-projects to {dz:.1f} mm; pose or intrinsics wrong")
            u, v = cam.width / 2.0, cam.height * 0.8
            base = {"view": view, "split": "fixture", "fixture": True}
            rows.append(dict(base, id=f"{scene_id}_v{k:02d}_pt", kind="waypoint",
                             text="FIXTURE (not a real label): place a waypoint 1 m ahead.",
                             answer={"type": "point", "px": [u, v]}))
            rows.append(dict(base, id=f"{scene_id}_v{k:02d}_ref", kind="waypoint",
                             text="FIXTURE (not a real label): place a waypoint 1 m ahead, keeping 30 cm from obstacles.",
                             answer={"type": "refusal", "reason": REFUSAL_REASONS[k % 2]}))
            rows.append(dict(base, id=f"{scene_id}_v{k:02d}_qa", kind="qa",
                             text="FIXTURE (not a real label): how far is <point> from the nearest obstacle?",
                             anchor={"px": [u, v]}, answer={"type": "distance", "value_m": round(float(rng.uniform(0.1, 3.0)), 2)}))
            k += 1
        if k < args.views_per_scene:
            raise RuntimeError(f"scene {scene_id}: only {k} views with floor in the bottom-centre patch")
        del g
        torch.cuda.empty_cache()
    write_jsonl(out / "instructions.jsonl", rows)
    print(f"wrote {len(rows)} fixture instructions over {len(rows) // 3} views to {out}")


if __name__ == "__main__":
    main()
