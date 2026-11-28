"""Write the InteriorGS scene split (scene ids only; no dataset content).

    conda run -n msg-nav python scripts/make_splits.py [--config configs/data_v0.toml]

Scene ids come from the download manifest (``<INTERIORGS_ROOT>/.manifest.json``). Refuses to
overwrite an existing split file: changing the split after training has started would leak
test scenes into training.
"""

import argparse
import json
from pathlib import Path

from msg_data.data_config import load_data_config
from msg_data.interiorgs.scene import INTERIORGS_ROOT
from msg_data.splits import make_splits, write_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_v0.toml")
    args = ap.parse_args()
    cfg = load_data_config(args.config).splits
    out = Path(cfg.file)
    if out.exists():
        raise SystemExit(f"{out} exists; delete it by hand if the split really must change")
    files = json.loads((INTERIORGS_ROOT / ".manifest.json").read_text())
    scenes = sorted({f.split("/")[0] for f in files if "/" in f})
    splits = make_splits(scenes, cfg.n_val, cfg.n_test, cfg.seed)
    write_splits(out, splits, note=f"InteriorGS, random by scene, seed {cfg.seed} (scripts/make_splits.py)")
    print({k: len(v) for k, v in splits.items()}, "->", out)


if __name__ == "__main__":
    main()
