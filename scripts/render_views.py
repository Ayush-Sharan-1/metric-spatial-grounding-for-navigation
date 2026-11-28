"""Render InteriorGS views for a split into a run folder (resumable per scene).

    conda run -n msg-nav python scripts/render_views.py --run data/runs/pilot --split train --max-scenes 10

Per scene: camera spots in free space inside rooms (``spots`` config), one view per spot with
a camera drawn from the ``camera`` ranges. Output: ``<run>/views/<scene>_vNN/`` in the
``msg_data.dataset`` format, and ``<run>/scenes/<scene>.json`` when a scene is complete.
Each scene's random stream is seeded from (config seed, scene number), so results do not depend
on which scenes were rendered before.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from msg_data.data_config import load_data_config
from msg_data.dataset import write_view
from msg_data.interiorgs.capture import render_view, sample_camera
from msg_data.interiorgs.render import to_device
from msg_data.interiorgs.scene import Scene
from msg_data.interiorgs.splat import decode
from msg_data.splits import load_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=("train", "val", "test"), required=True)
    ap.add_argument("--scenes", default="", help="comma-separated scene ids (default: the whole split)")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("overrides", nargs="*", help="config overrides, section.key=value")
    args = ap.parse_args()
    cfg = load_data_config(args.config, args.overrides)
    split_of = load_splits(cfg.splits.file)
    scenes = [s for s in args.scenes.split(",") if s] or sorted(s for s, sp in split_of.items() if sp == args.split)
    bad = [s for s in scenes if split_of.get(s) != args.split]
    if bad:
        raise SystemExit(f"not in split {args.split}: {bad[:5]}")
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    run = Path(args.run)
    (run / "scenes").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"config": args.config, "overrides": args.overrides}, indent=1))
    for i, sid in enumerate(scenes, 1):
        done = run / "scenes" / f"{sid}.json"
        if done.exists():
            continue
        t0 = time.time()
        scene = Scene(sid)
        rng = np.random.default_rng([cfg.seed, int(sid.split("_")[0])])
        spots = scene.sample_spots(cfg.spots.views_per_scene, rng, clearance_m=cfg.spots.clearance_m,
                                   min_spacing_m=cfg.spots.min_spacing_m)
        g = to_device(decode(scene.ply), "cuda")
        views = []
        for k, (xy, yaw, run_m) in enumerate(spots):
            if cfg.spots.heading == "random":
                yaw = float(rng.uniform(0, 2 * math.pi))
            cam = sample_camera(cfg.camera, rng)
            rgb, depth, meta = render_view(scene, g, xy, yaw, cam)
            meta["split"] = args.split
            meta["spot"] = {"free_run_m": run_m, "heading": cfg.spots.heading}
            name = f"{sid}_v{k:02d}"
            write_view(run / "views" / name, rgb, depth, meta)
            views.append(name)
        del g
        torch.cuda.empty_cache()
        done.write_text(json.dumps({"scene": sid, "split": args.split, "views": views}))
        print(f"[{i}/{len(scenes)}] {sid}: {len(views)} views, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
