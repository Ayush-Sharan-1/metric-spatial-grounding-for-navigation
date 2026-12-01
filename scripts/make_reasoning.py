"""Write Phase 4 reasoning traces for a run's waypoint instructions (``msg_data.reasoning``).

    conda run -n msg-nav python scripts/make_reasoning.py --run /mnt/e/.../runs/v0 [--workers 8] [--limit-scenes N]

Writes ``<run>/reasoning.jsonl``: one record per waypoint instruction, ``{"id", "case", "text",
"refs", "answer"}``; ``text`` has ``<refK>`` placeholders for the obstacles in ``refs``, whose
names SAM 3 fills in later (``scripts/name_obstacles.py``). Instructions the traces cannot
explain are counted and left out.
"""

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from pathlib import Path

from msg_data.data_config import load_data_config
from msg_data.dataset import write_jsonl
from msg_data.interiorgs.view_geometry import scene_occupancy, view_geometry
from msg_data.labels import LabelGeometry
from msg_data.reasoning import build_trace


def scene_job(job) -> tuple:
    sid, by_view, run, cfg = job
    occ = scene_occupancy(sid, cfg)
    rows, skipped = [], 0
    for view, recs in by_view.items():
        vg = view_geometry(run / view, cfg, occ, cache_dir=run / "cache" / "geometry")
        geo = LabelGeometry.from_view_geometry(vg, max_unseen_frac=cfg.labels.max_unseen_frac,
                                               bottom_edge_free=cfg.labels.bottom_edge_free)
        for r in recs:
            t = build_trace(r, geo, cfg.labels)
            if t is None:
                skipped += 1
            else:
                rows.append(t)
    return rows, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-scenes", type=int, default=0)
    ap.add_argument("--out", help="default <run>/reasoning.jsonl")
    ap.add_argument("--only-views", help="file with one view name per line")
    args = ap.parse_args()
    cfg = load_data_config(args.config)
    run = Path(args.run)
    only = set(Path(args.only_views).read_text().split()) if args.only_views else None
    by_scene = defaultdict(lambda: defaultdict(list))
    with open(run / "instructions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind", "waypoint") != "waypoint":
                continue
            v = r["view"]
            if only is not None and v.split("/")[1] not in only:
                continue
            by_scene[v.split("/")[1].rsplit("_v", 1)[0]][v].append(r)
    scenes = sorted(by_scene)[: args.limit_scenes or None]
    jobs = [(s, dict(by_scene[s]), run, cfg) for s in scenes]
    rows, skipped, t0 = [], 0, time.time()
    with mp.get_context("fork").Pool(max(1, args.workers)) as pool:
        for j, (r, k) in enumerate(pool.imap(scene_job, jobs), 1):
            rows += r
            skipped += k
            if j % 50 == 0:
                print(f"[{j}/{len(jobs)}] {len(rows)} traces, {time.time() - t0:.0f}s", flush=True)
    out = Path(args.out) if args.out else run / "reasoning.jsonl"
    write_jsonl(out, rows)
    print(f"{len(rows)} traces ({skipped} skipped) over {len(scenes)} scenes -> {out}")
    print("cases:", dict(Counter(r["case"] for r in rows)))
    n_refs = Counter(len(r["refs"]) for r in rows)
    n_px = sum(1 for r in rows for x in r["refs"] if x["px"] is not None)
    print("obstacles per trace:", dict(sorted(n_refs.items())), f"; marked with a point: {n_px}/{sum(k * v for k, v in n_refs.items())}")


if __name__ == "__main__":
    main()
