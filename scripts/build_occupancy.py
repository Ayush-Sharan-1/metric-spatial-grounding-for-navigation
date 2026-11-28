"""Build the splat occupancy (obstacle band) of InteriorGS scenes into the cache (resumable).

    conda run -n msg-nav python scripts/build_occupancy.py [--split train] [--max-scenes N]

Writes ``<cache_dir>/<scene>.npz`` (see ``msg_data.interiorgs.occupancy``). Scenes already in
the cache with the same parameters are skipped.
"""

import argparse
import time
from pathlib import Path

import torch

from msg_data.data_config import load_data_config
from msg_data.interiorgs.occupancy import build_scene_occupancy, load_occupancy, occupancy_params, save_occupancy
from msg_data.interiorgs.scene import Scene
from msg_data.splits import load_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--split", choices=("train", "val", "test", "all"), default="all")
    ap.add_argument("--max-scenes", type=int, default=0)
    args = ap.parse_args()
    cfg = load_data_config(args.config)
    split_of = load_splits(cfg.splits.file)
    scenes = sorted(s for s, sp in split_of.items() if args.split in ("all", sp))
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    cache = Path(cfg.occupancy.cache_dir)
    t0, done = time.time(), 0
    for i, sid in enumerate(scenes, 1):
        path = cache / f"{sid}.npz"
        occ = None
        if path.exists():
            try:
                occ = load_occupancy(path)
            except Exception:
                occ = None
        if occ is not None and occ["params"] == occupancy_params(cfg):
            continue
        save_occupancy(path, build_scene_occupancy(Scene(sid), cfg))
        torch.cuda.empty_cache()
        done += 1
        if done % 50 == 0 or i == len(scenes):
            print(f"{i}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"built {done}, cache {cache}")


if __name__ == "__main__":
    main()
