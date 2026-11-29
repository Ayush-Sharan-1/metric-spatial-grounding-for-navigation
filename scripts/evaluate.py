"""Score predictions against a run's labels (``msg_data.evaluate``).

    conda run -n msg-nav python scripts/evaluate.py --run /mnt/e/.../runs/v0 --split val \\
        --pred /mnt/e/.../runs/v0/eval/<name>/predictions_val.jsonl
    conda run -n msg-nav python scripts/evaluate.py --run ... --split val --oracle   # labels as predictions

Predictions are ``msg_model.infer`` records (``instruction_id``, ``pred``). Every waypoint
instruction of the split must have one (``--allow-missing`` counts missing ones as unparsed).
Writes ``judged_<split>.jsonl`` and ``summary_<split>.json`` next to the predictions (for
``--oracle``: ``<run>/eval/oracle/``) and prints the headline numbers.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from msg_data.data_config import load_data_config
from msg_data.dataset import load_instructions
from msg_data.evaluate import TOLERANCES, TRAIN_TOL, judge_records, overall_correct, summarise

CHUNK_SCENES = 5


def judge_chunk(job) -> list:
    recs, preds, run, cfg = job
    return judge_records(recs, preds, run, cfg)


def headline(s: dict) -> str:
    pa, pw = s["pointing_all_feasible"], s["pointing_when_pointed"]
    tols = list(TOLERANCES) + [TRAIN_TOL]
    lines = [f"n={s['n']} (feasible {s['n_feasible']}, infeasible {s['n_infeasible']}), parsed {s['parse_rate']}, "
             f"overall correct {s.get('overall_correct')}",
             "pointing success, all feasible:   " + "  ".join(f"{t} {pa[t]}" for t in tols),
             "pointing success, when pointed:   " + "  ".join(f"{t} {pw[t]}" for t in tols),
             f"refusal precision {s['refusal_precision']}  recall {s['refusal_recall']}  | false acceptance "
             f"{s['false_acceptance_rate']}  false refusal {s['false_refusal_rate']}",
             f"not visible: precision {s['not_visible_precision']} recall {s['not_visible_recall']} | no valid: "
             f"precision {s['no_valid_waypoint_precision']} recall {s['no_valid_waypoint_recall']}",
             f"misses: distance to region {s['miss_dist_region_m']}, to named spot {s['miss_dist_named_m']}, "
             f"clearance shortfall {s['miss_clearance_shortfall_m']}, landed on {s['miss_cell']}",
             "confusion (gold -> predicted): " + json.dumps(s["confusion"])]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--pred", help="predictions JSONL")
    ap.add_argument("--oracle", action="store_true", help="use the labels as predictions (checks the evaluator)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N instructions (debugging)")
    args = ap.parse_args()
    if bool(args.pred) == args.oracle:
        ap.error("give exactly one of --pred and --oracle")
    cfg = load_data_config(args.config)
    run = Path(args.run)
    recs = [r for r in load_instructions(run, args.split) if r.get("kind") == "waypoint"]
    recs.sort(key=lambda r: r["id"])
    if args.limit:
        recs = recs[:args.limit]
    if args.oracle:
        preds = {r["id"]: r["answer"] for r in recs}
        out_dir = run / "eval" / "oracle"
    else:
        preds = {}
        with open(args.pred) as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    preds[p["instruction_id"]] = p["pred"]
        out_dir = Path(args.pred).parent
        missing = [r["id"] for r in recs if r["id"] not in preds]
        if missing and not args.allow_missing:
            raise SystemExit(f"{len(missing)} instructions have no prediction (e.g. {missing[:3]}); use --allow-missing")
        for i in missing:
            preds[i] = {"type": "unparsed"}
    by_scene = {}
    for r in recs:
        by_scene.setdefault(r["view"].split("/")[1].rsplit("_v", 1)[0], []).append(r)
    scenes = sorted(by_scene)
    jobs = []
    for i in range(0, len(scenes), CHUNK_SCENES):
        rs = [r for s in scenes[i:i + CHUNK_SCENES] for r in by_scene[s]]
        jobs.append((rs, {r["id"]: preds[r["id"]] for r in rs}, run, cfg))
    rows = []
    with mp.get_context("fork").Pool(max(1, args.workers)) as pool:
        for chunk in pool.imap(judge_chunk, jobs):
            rows += chunk
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"judged_{args.split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = summarise(rows)
    s["overall_correct"] = overall_correct(rows)
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(s, indent=1))
    print(headline(s))
    print(f"-> {out_dir}/summary_{args.split}.json")


if __name__ == "__main__":
    main()
