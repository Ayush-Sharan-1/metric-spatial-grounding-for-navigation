"""Zero-shot baselines (Phase 2): Molmo2-4B and Molmo2-ER on a split, without training.

    conda run -n msg-nav python scripts/run_zero_shot.py --run /mnt/e/.../runs/v0 --split val \\
        --model 4B --variant bare [--limit 50] [--batch-size 4]

Variants (user decision: run both):
- ``bare``: the instruction alone, exactly what the trained model sees.
- ``format``: the instruction plus a note on the allowed answers (``FORMAT_NOTE``), so a model
  that has never seen our refusal sentences gets a fair chance to refuse.

Writes ``<run>/eval/zs_<model>_<variant>/predictions_<split>.jsonl`` (``msg_model.infer``
records), resuming if it exists. Score with ``scripts/evaluate.py --pred ...``.
"""

import argparse
import json
from pathlib import Path

from msg_data.dataset import load_instructions
from msg_model.build import load_base, load_processor
from msg_model.config import REVISIONS
from msg_model.formatting import REFUSALS, render_prompt
from msg_model.infer import predict

MODELS = {"4B": "allenai/Molmo2-4B", "ER": "allenai/Molmo2-ER"}
FORMAT_NOTE = (" If such a spot exists, point to it. If no spot meets the request, answer exactly "
               f"\"{REFUSALS['no_valid_waypoint']}\" If the spot is hidden or outside the image, answer exactly "
               f"\"{REFUSALS['not_visible']}\"")


def prompt_fn(variant: str):
    if variant == "bare":
        return render_prompt
    return lambda ins, w, h: render_prompt(ins, w, h) + FORMAT_NOTE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--variant", choices=["bare", "format"], required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="only the first N instructions (by id)")
    ap.add_argument("--out", help="override the predictions path")
    args = ap.parse_args()
    run = Path(args.run)
    recs = sorted((r for r in load_instructions(run, args.split) if r.get("kind") == "waypoint"), key=lambda r: r["id"])
    if args.limit:
        recs = recs[:args.limit]
    out = Path(args.out) if args.out else run / "eval" / f"zs_{args.model}_{args.variant}" / f"predictions_{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["instruction_id"] for line in f if line.strip()}
    todo = [r for r in recs if r["id"] not in done]
    print(f"{len(recs)} instructions, {len(done)} already done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        return
    repo = MODELS[args.model]
    processor = load_processor(repo, REVISIONS[repo])
    model = load_base(repo, REVISIONS[repo])
    predict(model, processor, run, todo, arm=f"zs_{args.model}_{args.variant}", batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, prompt_fn=prompt_fn(args.variant), out_path=out, append=True,
            log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
