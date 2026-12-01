"""Name the obstacles of the Phase 4 reasoning traces from SAM 3's hits (msg-nav env).

    conda run -n msg-nav python scripts/name_obstacles.py --run /mnt/e/.../runs/v0 [--min-score 0.5]

Per obstacle point (``refs`` in ``<run>/reasoning.jsonl``, hits in ``<run>/sam3_hits.jsonl`` from
``scripts/sam3_detect.py``): the name is the word of the highest-scoring SAM 3 mask covering the
point, if its score is at least ``--min-score``; else no name ("an obstacle" in the text).
Cross-check (user decision, 2026-11-30): the InteriorGS object whose box footprint (grown 5 cm)
holds the obstacle's floor point; if both have a name and they disagree, SAM 3's name is used and
the obstacle is flagged (``name_flag: "igs_disagrees"``) for the user's review. Only concrete
InteriorGS types count (``CONCRETE``); vague ones ("other", "wall design") never flag.

Writes ``<run>/reasoning_named.jsonl`` (the traces with ``name``, ``name_score``, ``igs_name``,
``name_flag`` on each ref) and prints how many were named and flagged.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from msg_data import geometry as G
from msg_data.dataset import write_jsonl

ROOT = Path(os.environ.get("INTERIORGS_ROOT", Path.home() / "datasets" / "interiorgs"))
# Names that mean the same thing (lower case); otherwise names agree if one ends with the other
# ("dining table" / "table").
SYNONYMS = [{"sofa", "multi person sofa", "couch"}, {"coffee table", "teatable", "tea table", "table"},
            {"nightstand", "bedside table", "table"}, {"tv cabinet", "tv stand", "cabinet"}, {"bookshelf", "bookcase", "shelf"},
            {"cabinet", "storage cabinet", "display cabinet", "sideboard"}, {"plant", "green plants", "potted plant"},
            {"refrigerator", "freezer"}, {"desk", "table"}, {"stool", "bar stool", "chair"},
            {"chair", "armchair", "office chair", "dining chair", "massage chair", "high chair"}]
# InteriorGS types concrete enough to disagree with (others, like "other", "wall design" or
# "live streaming equipment", are too vague: no flag).
CONCRETE = {"chair", "table", "wardrobe", "stool", "plant", "multi person sofa", "sofa", "armchair", "side table",
            "cabinet", "teatable", "tea table", "display cabinet", "trash can", "shelf", "bedside table", "bed",
            "storage rack", "basket", "floor lamp", "desk", "freezer", "storage cabinet", "toilet", "refrigerator",
            "tv cabinet", "dining table", "washing machine", "massage chair", "water dispenser", "conference table",
            "bookcase", "bookshelf", "coffee table", "dresser", "piano", "bench", "ottoman", "sideboard", "bathtub",
            "office chair", "dining chair", "bar stool", "crib", "high chair", "reception", "basin cabinet",
            "partition", "door", "window", "curtain", "kitchen counter", "fireplace", "radiator"}


# Words SAM 3 was asked (InteriorGS's own types among them) -> the name used in the reasoning.
DISPLAY = {"multi person sofa": "sofa", "background wall": "wall", "wall design": "wall", "wall panels": "wall",
           "wall design combination": "wall", "functional bed": "bed", "sideboards": "sideboard", "fridge": "refrigerator",
           "laundry cabinets": "laundry cabinet", "flowerpot": "plant pot", "landscape plants": "plants",
           "shower room partition": "shower partition", "entrance hall cabinet": "cabinet", "goods shelves": "shelves",
           "flat exhibition stand": "display stand", "styling column": "column", "vertical air conditioning": "air conditioner",
           "wall-mounted air conditioner": "air conditioner", "hand sink combination": "sink", "teatable": "coffee table",
           "tea table": "coffee table", "green plants": "plants", "basin cabinet": "sink cabinet", "elevator stall": "elevator",
           "bar counter": "counter", "pool table": "pool table", "cat tower": "cat tree", "kart": "go-kart"}
# Words never used as a name: too vague, or a thing lying on the obstacle rather than the obstacle
# (the next-best word covering the point is used instead, else "an obstacle").
DROP = {"amusement facilities", "decoration combination", "medical devices", "live streaming equipment",
        "acoustic equipment", "sports equipment combination", "container", "boxed food", "book", "book combination",
        "pillow", "blanket", "seat cushion", "carpet", "decorative painting", "shoe", "wedding dress", "other",
        "ornament", "toy", "toy animals", "toy car", "ball", "umbrella", "tire", "vase", "person", "mannequin", "pet",
        "musical instrument", "platform", "washing station", "decoration", "goods", "fresh food", "dessert", "cake"}


def display_name(word: str) -> str | None:
    """The name a SAM 3 word gets in the reasoning ("bed combination" -> "bed"), or None if unusable."""
    w = norm(word)
    if w in DROP:
        return None
    if w in DISPLAY:
        return DISPLAY[w]
    if w.endswith(" combination"):
        w = w[: -len(" combination")]
        return None if w in DROP else DISPLAY.get(w, w)
    return word.strip() if word.strip() == "TV cabinet" else w


def norm(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").split())


def agree(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    if a == b or a.endswith(" " + b) or b.endswith(" " + a):
        return True
    return any(a in s and b in s for s in SYNONYMS)


def in_polygon(p, poly) -> bool:
    x, y = p
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def scene_footprints(sid: str) -> list:
    """(name, footprint grown 5 cm, area) of the floor-standing InteriorGS objects of a scene."""
    out = []
    for o in json.loads((ROOT / sid / "labels.json").read_text()):
        if "bounding_box" not in o:
            continue
        c = np.array([[p["x"], p["y"], p["z"]] for p in o["bounding_box"]])
        if c[:, 2].min() > 0.1:
            continue
        b = c[np.argsort(c[:, 2])[:4], :2]
        ctr = b.mean(0)
        b = b[np.argsort(np.arctan2(b[:, 1] - ctr[1], b[:, 0] - ctr[0]))]
        off = b - ctr
        grown = ctr + off * (1 + 0.05 / np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1e-6))
        area = 0.5 * abs(np.dot(b[:, 0], np.roll(b[:, 1], 1)) - np.dot(b[:, 1], np.roll(b[:, 0], 1)))
        out.append((norm(o["label"]), grown, area))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--reasoning", help="default <run>/reasoning.jsonl")
    ap.add_argument("--hits", help="default <run>/sam3_hits.jsonl")
    ap.add_argument("--out", help="default <run>/reasoning_named.jsonl")
    ap.add_argument("--all", action="store_true", help="write every trace, also of views SAM 3 has not seen (unnamed)")
    args = ap.parse_args()
    run = Path(args.run)
    hits = {}
    with open(args.hits or run / "sam3_hits.jsonl") as f:
        for line in f:
            hits.update(json.loads(line)["hits"])
    hit_views = {k.split("/")[0].rsplit("_p", 1)[0] for k in hits}
    traces = [t for t in (json.loads(line) for line in open(args.reasoning or run / "reasoning.jsonl"))
              if args.all or t["id"].rsplit("_p", 1)[0] in hit_views]
    fps, poses = {}, {}
    stats, names, flagged = Counter(), Counter(), Counter()
    out = []
    for t in traces:
        view = t["id"].rsplit("_p", 1)[0]
        sid = view.rsplit("_v", 1)[0]
        for k, r in enumerate(t["refs"]):
            r = dict(r, name=None, name_score=None, igs_name=None, name_flag=None)
            stats["refs"] += 1
            h = hits.get(f"{t['id']}/{k}")
            if r.get("px") is None or h is None:
                stats["no point or not detected"] += 1
            else:
                for hit in h:  # best-scoring usable word covering the point
                    name = display_name(hit[0])
                    if name is not None and hit[1] >= args.min_score:
                        r["name"], r["name_score"] = name, hit[1]
                        break
            if sid not in fps:
                fps[sid] = scene_footprints(sid)
            if view not in poses:
                meta = json.loads((run / "views" / view / "meta.json").read_text())
                poses[view] = G.robot_frame(np.asarray(meta["T_world_cam"], dtype=np.float64))
            w = G.transform(np.array([r["xy"][0], r["xy"][1], 0.0]), poses[view])[:2]
            holding = [(a, n) for n, poly, a in fps[sid] if in_polygon(w, poly)]
            if holding:
                r["igs_name"] = min(holding)[1]
            if r["name"]:
                stats["named"] += 1
                names[r["name"]] += 1
                if r["igs_name"] in CONCRETE and not agree(r["name"], r["igs_name"]):
                    r["name_flag"] = "igs_disagrees"
                    stats["flagged"] += 1
                    flagged[(r["name"], r["igs_name"])] += 1
            t["refs"][k] = r
        if len(t["refs"]) == 2 and t["refs"][0].get("name") and t["refs"][0]["name"] == t["refs"][1].get("name"):
            # "the curtain ... Also: the curtain": the second mention adds nothing
            t["refs"] = t["refs"][:1]
            t["text"] = "\n".join(line for line in t["text"].split("\n") if "<ref1>" not in line and "<ref1:nopx>" not in line)
            stats["second mention dropped (same name)"] += 1
        out.append(t)
    path = Path(args.out) if args.out else run / "reasoning_named.jsonl"
    write_jsonl(path, out)
    n = max(stats["refs"], 1)
    print(f"{stats['refs']} obstacles: named {stats['named']} ({100 * stats['named'] / n:.1f}%), "
          f"flagged {stats['flagged']} ({100 * stats['flagged'] / n:.1f}%) -> {path}")
    if stats["second mention dropped (same name)"]:
        print(f"second mention dropped (same name as the first): {stats['second mention dropped (same name)']}")
    print("most common names:", names.most_common(15))
    print("most common disagreements (SAM 3, InteriorGS):", flagged.most_common(15))


if __name__ == "__main__":
    main()
