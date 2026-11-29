"""Write auxiliary measuring questions (prompt type F) for the views of a run.

    conda run -n msg-nav python scripts/make_measure.py --run /mnt/e/.../runs/v0 [--per-view 2] [--workers 8]

Writes ``<run>/measure.jsonl``: instruction records with ``kind: "measure"``, ``measure`` (the
question kind), ``text``, ``answer: {"type": "distance", "value_m"}`` (centimetres), an
``anchor: {"px": [u, v]}`` (plus ``"px2"`` for a second point) for questions about marked
points, and ``details``. Kept apart from
``instructions.jsonl`` so relabelling the waypoint prompts leaves them alone; training adds
them with ``train.measure = true``. Each view's random stream is seeded from (config seed,
scene, view, 2); the output does not depend on the number of workers.
"""

import argparse
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import numpy as np

from msg_data.data_config import load_data_config
from msg_data.dataset import read_meta, write_jsonl
from msg_data.interiorgs.view_geometry import scene_occupancy, view_geometry
from msg_data.labels import LabelGeometry
from msg_data.measure import FAMILIES, fmt_answer, view_questions


def scene_job(job) -> list:
    views, cfg, cache_dir, per_view = job
    sid = views[0].name.rsplit("_v", 1)[0]
    occ = scene_occupancy(sid, cfg)
    rows, counts = [], {f: 0 for f in FAMILIES}
    for v in views:
        k = int(v.name.rsplit("_v", 1)[1])
        vg = view_geometry(v, cfg, occ, cache_dir=cache_dir)
        geo = LabelGeometry.from_view_geometry(vg, max_unseen_frac=cfg.labels.max_unseen_frac,
                                         bottom_edge_free=cfg.labels.bottom_edge_free)
        rng = np.random.default_rng([cfg.seed, int(sid.split("_")[0]), k, 2])
        split = read_meta(v).get("split")
        for i, (kind, text, value, anchor, details) in enumerate(view_questions(geo, rng, per_view, counts)):
            rec = {"id": f"{v.name}_m{i}", "view": f"views/{v.name}", "split": split, "kind": "measure", "measure": kind,
                   "text": text, "answer": {"type": "distance", "value_m": fmt_answer(value)}, "details": details}
            if anchor is not None:
                rec["anchor"] = {k: [float(p[0]), float(p[1])] for k, p in anchor.items()}
            rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--per-view", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-scenes", type=int, default=0)
    ap.add_argument("--out", help="default <run>/measure.jsonl")
    args = ap.parse_args()
    cfg = load_data_config(args.config)
    run = Path(args.run)
    by_scene = {}
    for v in sorted(p for p in (run / "views").iterdir() if p.is_dir()):
        by_scene.setdefault(v.name.rsplit("_v", 1)[0], []).append(v)
    scenes = sorted(by_scene)[: args.limit_scenes or None]
    jobs = [(by_scene[s], cfg, run / "cache" / "geometry", args.per_view) for s in scenes]
    rows, t0 = [], time.time()
    with mp.get_context("fork").Pool(max(1, args.workers)) as pool:
        for j, r in enumerate(pool.imap(scene_job, jobs), 1):
            rows += r
            if j % 50 == 0:
                print(f"[{j}/{len(jobs)}] {len(rows)} questions, {time.time() - t0:.0f}s", flush=True)
    out = Path(args.out) if args.out else run / "measure.jsonl"
    write_jsonl(out, rows)
    n_views = sum(len(by_scene[s]) for s in scenes)
    print(f"{len(rows)} questions over {n_views} views ({len(rows) / max(n_views, 1):.2f} per view) -> {out}")
    print("kinds:", dict(Counter(r["measure"] for r in rows)))
    print("splits:", dict(Counter(r["split"] for r in rows)))
    for k in sorted({r["measure"] for r in rows}):
        v = np.array([r["answer"]["value_m"] for r in rows if r["measure"] == k])
        print(f"  {k}: median {np.median(v):.2f} m, 10-90% {np.percentile(v, 10):.2f}-{np.percentile(v, 90):.2f} m")


if __name__ == "__main__":
    main()
