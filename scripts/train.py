"""Train arm A3 (LoRA, RGB) or A4 (LoRA + XYZ branch) on a run's instructions.

    conda run -n msg-nav python scripts/train.py --run /mnt/e/.../runs/v0 --arm A3 --out runs_train/a3 \\
        [--config configs/train_v0.toml] [--resume] [key=value overrides, e.g. train.steps=200]

Overfit check (tiny subset, validated on itself):
    ... --arm A3 --out .../overfit_a3 train.limit_train=64 val.use_train_subset=true val.n=64 \\
        val.every=50 train.steps=200 train.micro_batch=2 train.accumulation=4

Writes metrics.jsonl, last.pt, best.pt, train_config.json and done.json to ``--out``
(``msg_model.train``).
"""

import argparse

from msg_model.config import load_train_config
from msg_model.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arm", choices=["A3", "A4"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/train_v0.toml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_train_config(args.config, args.overrides)
    train(cfg, args.arm, args.run, args.out, resume=args.resume, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
