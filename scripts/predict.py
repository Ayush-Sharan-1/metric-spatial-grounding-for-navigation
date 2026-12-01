"""Predictions of a trained checkpoint (arm A3 or A4) on a split, for scoring (Phase 3).

    conda run -n msg-nav python scripts/predict.py --run /mnt/e/.../runs/v0 --ckpt .../best.pt \\
        --split test --out .../predictions_test.jsonl [--batch-size 8] [--limit 50]

The model is rebuilt from the configuration and arm saved in the checkpoint (the same LoRA, XYZ
branch and prompt settings as in training), then the checkpoint's trainable weights are loaded.
Waypoint instructions only, as in ``scripts/run_zero_shot.py``; the same ``msg_model.infer``
records, resuming if ``--out`` exists. Score with ``scripts/evaluate.py --pred ...``.
"""

import argparse
import json
from pathlib import Path

import torch

from msg_data.dataset import load_instructions
from msg_model.build import build_model, load_trainable_state
from msg_model.config import train_config_from_dict
from msg_model.infer import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", required=True, help="best.pt or last.pt from scripts/train.py")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True, help="predictions JSONL (appended to if it exists)")
    ap.add_argument("--arm", choices=["A3", "A4"], help="check that the checkpoint is this arm")
    ap.add_argument("--label", help="the records' arm field (default: the checkpoint's arm)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N instructions (by id)")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arm, cfg = ckpt["arm"], train_config_from_dict(ckpt["config"])
    if args.arm and args.arm != arm:
        raise SystemExit(f"{args.ckpt} is arm {arm}, not {args.arm}")

    recs = sorted((r for r in load_instructions(run, args.split) if r.get("kind") == "waypoint"), key=lambda r: r["id"])
    if args.limit:
        recs = recs[:args.limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["instruction_id"] for line in f if line.strip()}
    todo = [r for r in recs if r["id"] not in done]
    print(f"{args.ckpt}: arm {arm}, step {ckpt.get('step')}; {len(recs)} instructions, {len(done)} already done, "
          f"{len(todo)} to go -> {out}", flush=True)
    if not todo:
        return

    model, processor = build_model(cfg, arm)
    load_trainable_state(model, ckpt["trainable"])
    del ckpt
    predict(model, processor, run, todo, arm=args.label or arm, use_xyz=arm == "A4", batch_size=args.batch_size,
            max_new_tokens=cfg.model.max_new_tokens, z_only=cfg.geo.z_only, out_path=out, append=True,
            log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
