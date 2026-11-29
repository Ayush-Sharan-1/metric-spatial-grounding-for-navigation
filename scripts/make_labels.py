"""Write waypoint instructions (prompt types A + D + G) for the views of a run.

    conda run -n msg-nav python scripts/make_labels.py --run data/runs/pilot_v2 [--workers 8]

Writes ``<run>/instructions.jsonl`` in the ``msg_data.dataset`` instruction format, with the
prompt parameters and the outcome details kept for auditing (``prompt``, ``label``,
``near_miss``). Each view's random stream is seeded from (config seed, scene, view).

Views (sorted by name) are labelled in fixed groups of ``CHUNK_SCENES`` scenes, in parallel.
Refusal shortfalls carry over from view to view within a group (many views cannot supply a
refusal), so each group's shares approach the configured ones. The output depends on the
config and the views, not on the number of workers.

The slow part of a view's geometry (the depth-noise overrule, about 1 s) is saved in
``<run>/cache/geometry`` and reused while the geometry and occupancy settings and the depth
image are unchanged (``view_geometry``): relabelling with new prompt settings is quick.

A spot on an obstacle counts as seen when the camera sees that obstacle's front and the floor
from there to the spot is occupied all the way (``LabelGeometry._obstacle_covering_seen``). That
trace can also run through a wall, or furniture standing against one, to a spot really behind
it; such instructions get ``"wall_flag"`` (``Scene.wall_flag``), with ``label.trace_from`` (the
seen surface, robot frame). Their labels are kept as computed.
"""

import argparse
import copy
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import numpy as np

from msg_data.data_config import load_data_config
from msg_data.dataset import read_meta, write_jsonl
from msg_data import geometry as G
from msg_data.interiorgs.scene import Scene
from msg_data.interiorgs.view_geometry import scene_occupancy, view_geometry
from msg_data.labels import LabelGeometry, make_view_prompts

CHUNK_SCENES = 10


def label_chunk(job) -> list:
    views, cfg, cache_dir = job
    rows, occ, scenes = [], {}, {}
    for v in views:
        sid, k = v.name.rsplit("_v", 1)
        if sid not in occ:
            occ.clear()
            occ[sid] = scene_occupancy(sid, cfg)
            scenes.clear()
            scenes[sid] = Scene(sid)
        vg = view_geometry(v, cfg, occ[sid], cache_dir=cache_dir)
        geo = LabelGeometry.from_view_geometry(vg, max_unseen_frac=cfg.labels.max_unseen_frac,
                                         bottom_edge_free=cfg.labels.bottom_edge_free)
        rng = np.random.default_rng([cfg.seed, int(sid.split("_")[0]), int(k), 1])
        split = read_meta(v).get("split")
        # Carry refusal shortfalls over: many views (open rooms) cannot supply a refusal, so the
        # views that can are asked for more until the running shares reach the targets.
        lc = copy.copy(cfg.labels)
        n_done, per = len(rows), cfg.labels.prompts_per_view
        for key, reason in (("no_valid_share", "no_valid_waypoint"), ("not_visible_share", "not_visible")):
            target = getattr(cfg.labels, key)
            have = sum(r["answer"].get("reason") == reason for r in rows)
            setattr(lc, key, float(np.clip(target + (target * (n_done + per) - have - target * per) / per, 0.0, 0.4)))
        for i, (p, o, tags) in enumerate(make_view_prompts(geo, lc, rng)):
            answer = {"type": "point", "px": o["px"]} if o["type"] == "point" else {"type": "refusal", "reason": o["reason"]}
            label = {key: o[key] for key in ("xy", "moved_m", "tolerance_m", "max_clearance_m", "why", "trace_from") if key in o}
            if "trace_from" in o:
                T = vg["pixels"]["T_world_robot"]
                seen_w, spot_w = (G.transform(np.array([q[0], q[1], 0.0]), T)[:2] for q in (o["trace_from"], p.nominal_xy()))
                flag = scenes[sid].wall_flag(seen_w, spot_w)
                if flag:
                    tags = dict(tags, wall_flag=flag)
            rows.append({"id": f"{v.name}_p{i}", "view": f"views/{v.name}", "split": split, "kind": "waypoint",
                         "text": p.text(), "answer": answer, "prompt": p.to_dict(), "label": label, **tags})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--workers", type=int, default=8, help="parallel processes (about 0.3 GB each)")
    ap.add_argument("--no-cache", action="store_true", help="do not read or write <run>/cache/geometry")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_data_config(args.config, args.overrides)
    run = Path(args.run)
    views = sorted(p for p in (run / "views").iterdir() if p.is_dir())
    cache_dir = None if args.no_cache else run / "cache" / "geometry"
    by_scene = {}
    for v in views:
        by_scene.setdefault(v.name.rsplit("_v", 1)[0], []).append(v)
    scenes = sorted(by_scene)
    jobs = [([v for s in scenes[i:i + CHUNK_SCENES] for v in by_scene[s]], cfg, cache_dir)
            for i in range(0, len(scenes), CHUNK_SCENES)]
    rows, t0 = [], time.time()
    with mp.get_context("fork").Pool(max(1, args.workers)) as pool:
        for j, chunk_rows in enumerate(pool.imap(label_chunk, jobs), 1):
            rows += chunk_rows
            print(f"[{j}/{len(jobs)}] {len(rows)} instructions, {time.time() - t0:.0f}s", flush=True)
    write_jsonl(run / "instructions.jsonl", rows)
    n = len(rows)
    kinds = Counter(r["answer"]["type"] if r["answer"]["type"] == "point" else r["answer"]["reason"] for r in rows)
    print(f"{n} instructions over {len(views)} views ({n / max(len(views), 1):.1f} per view)")
    print("answers:", {k: f"{100 * c / n:.1f}%" for k, c in kinds.items()})
    print("types:", dict(Counter(r["prompt"]["type"] for r in rows)),
          "| with clearance:", f"{100 * sum(r['prompt']['clearance_cm'] is not None for r in rows) / n:.0f}%",
          "| near-miss pairs:", sum(r.get("role") == "negative" for r in rows))
    traced = [r for r in rows if "trace_from" in r["label"]]
    print(f"spots seen as the front of a deep obstacle: {len(traced)}; wall-flagged:",
          dict(Counter(r["wall_flag"] for r in traced if "wall_flag" in r)),
          "| their answers:", dict(Counter(r["answer"].get("reason", "point") for r in traced)))
    pts = [r for r in rows if r["answer"]["type"] == "point"]
    moved = np.array([r["label"]["moved_m"] for r in pts])
    print(f"points: label moved off the named spot in {100 * (moved > 0).mean():.1f}% (median move when moved "
          f"{100 * np.median(moved[moved > 0]) if (moved > 0).any() else 0:.0f} cm)")
    d = np.array([np.hypot(*r["prompt"]["nominal_xy"]) for r in pts])
    print("point prompts by named distance:", {f"{lo}-{lo + 1}m": int(((d >= lo) & (d < lo + 1)).sum()) for lo in range(0, 4)})


if __name__ == "__main__":
    main()
