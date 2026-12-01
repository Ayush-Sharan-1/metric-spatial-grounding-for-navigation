"""SAM 3 hits at the obstacle points of the Phase 4 reasoning traces (runs in the ``sam3`` env).

    conda run -n sam3 python scripts/sam3_detect.py --run /mnt/e/.../runs/v0 [--limit-views N] [--save-masks DIR]

For every view with marked obstacles (``refs`` with a ``px`` in ``<run>/reasoning.jsonl``), asks
SAM 3 (facebook/sam3, gated; the user's Hugging Face login must have access) for each word of the
view's vocabulary: the floor-standing object types in the scene's InteriorGS labels (a box from
the floor, at least 10 cm tall) plus ``COMMON``. Records, per obstacle point, every word with an
instance mask covering at least ``--min-cover`` of a ``--radius`` px disc around it, with the best
such instance's score and covered share: ``<run>/sam3_hits.jsonl``, one line per view
``{"view", "vocab", "hits": {"<trace id>/<k>": [[word, score, cover], ...]}}``. Resumable (views already
in the output are skipped). ``scripts/name_obstacles.py`` (msg-nav env) picks the names.

Standalone on purpose: the sam3 env has transformers 5.x and no msg_data.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Everyday things a robot meets on the floor, asked in every view on top of the scene's own types.
COMMON = ["wall", "door", "sofa", "armchair", "chair", "table", "coffee table", "dining table", "desk",
          "bed", "cabinet", "wardrobe", "shelf", "bookshelf", "TV cabinet", "refrigerator",
          "washing machine", "toilet", "bathtub", "kitchen counter", "stool", "bench", "plant",
          "floor lamp", "trash can", "box", "ottoman", "dresser", "nightstand", "piano", "column",
          "partition", "railing", "stairs", "curtain", "window", "glass door", "radiator", "fireplace"]
# InteriorGS types never asked (not things on the floor, or too vague to name).
SKIP = {"floor", "ceiling", "room", "other", "wall", "door", "window", "pool"}
ROOT = Path(os.environ.get("INTERIORGS_ROOT", Path.home() / "datasets" / "interiorgs"))


def scene_vocab(sid: str) -> list:
    """Floor-standing object types of a scene (lower case, underscores as spaces)."""
    out = set()
    for o in json.loads((ROOT / sid / "labels.json").read_text()):
        if "bounding_box" not in o:
            continue
        z = [p["z"] for p in o["bounding_box"]]
        name = o["label"].strip().lower().replace("_", " ")
        if min(z) <= 0.1 and max(z) - min(z) >= 0.1 and name not in SKIP:
            out.add(name)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--reasoning", help="default <run>/reasoning.jsonl")
    ap.add_argument("--out", help="default <run>/sam3_hits.jsonl")
    ap.add_argument("--threshold", type=float, default=0.3, help="instance score kept (names use a stricter one later)")
    ap.add_argument("--radius", type=float, default=10.0, help="px: disc around each obstacle point")
    ap.add_argument("--min-cover", type=float, default=0.2, help="share of the disc a mask must cover")
    ap.add_argument("--limit-views", type=int, default=0)
    ap.add_argument("--only-views", help="file with one view name per line")
    ap.add_argument("--shard", help="i/n: only every n-th view (sorted), starting at i (0-based)")
    ap.add_argument("--save-masks", help="dir: also save each view's masks (for review sheets)")
    args = ap.parse_args()
    run = Path(args.run)
    out_path = Path(args.out) if args.out else run / "sam3_hits.jsonl"

    refs_by_view = defaultdict(list)  # view -> [(key, u, v)]
    with open(args.reasoning or run / "reasoning.jsonl") as f:
        for line in f:
            t = json.loads(line)
            view = t["id"].rsplit("_p", 1)[0]
            for k, r in enumerate(t["refs"]):
                if r.get("px") is not None:
                    refs_by_view[view].append((f"{t['id']}/{k}", r["px"][0], r["px"][1]))
    views = sorted(refs_by_view)
    if args.only_views:
        keep = set(Path(args.only_views).read_text().split())
        views = [v for v in views if v in keep]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        views = views[i::n]
    views = views[: args.limit_views or None]
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["view"] for line in f}
    todo = [v for v in views if v not in done]
    print(f"{len(views)} views with obstacle points, {len(todo)} to do", flush=True)
    if not todo:
        return

    from transformers import Sam3Model, Sam3Processor
    dev = "cuda"
    model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.bfloat16).to(dev).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    text_cache = {}

    def text_embeds(word):
        if word not in text_cache:
            ti = proc(text=word, return_tensors="pt").to(dev)
            with torch.inference_mode():
                # forward() reads .pooler_output from what it is given, so keep the whole output
                text_cache[word] = (model.get_text_features(**ti, return_dict=True), ti["attention_mask"])
        return text_cache[word]

    vocab_cache = {}
    t0 = time.time()
    with open(out_path, "a") as fout:
        for j, view in enumerate(todo, 1):
            sid = view.rsplit("_v", 1)[0]
            if sid not in vocab_cache:
                vocab_cache[sid] = sorted(set(scene_vocab(sid)) | set(COMMON))
            vocab = vocab_cache[sid]
            img = Image.open(run / "views" / view / "rgb.png").convert("RGB")
            ii = proc(images=img, return_tensors="pt").to(dev)
            hits = {key: [] for key, _, _ in refs_by_view[view]}
            discs = {}
            masks_out = {}
            with torch.inference_mode():
                vis = model.get_vision_features(pixel_values=ii["pixel_values"].to(torch.bfloat16))
                for word in vocab:
                    te, am = text_embeds(word)
                    outputs = model(vision_embeds=vis, text_embeds=te, attention_mask=am)
                    res = proc.post_process_instance_segmentation(outputs, threshold=args.threshold, mask_threshold=0.5,
                                                                  target_sizes=[(img.height, img.width)])[0]
                    if len(res["scores"]) == 0:
                        continue
                    masks = res["masks"].bool().cpu().numpy()
                    scores = res["scores"].float().cpu().numpy()
                    for key, u, v in refs_by_view[view]:
                        # Obstacle points sit at the obstacle's lowest visible edge, where masks
                        # often stop a few pixels short: use the share of a small disc covered.
                        disc = discs.get((u, v))
                        if disc is None:
                            yy, xx = np.ogrid[:img.height, :img.width]
                            disc = discs[(u, v)] = (yy - v) ** 2 + (xx - u) ** 2 <= args.radius ** 2
                        frac = masks[:, disc].mean(1)
                        i = int(np.argmax(np.where(frac >= args.min_cover, scores, -1)))
                        if frac[i] >= args.min_cover:
                            hits[key].append([word, round(float(scores[i]), 4), round(float(frac[i]), 3)])
                    if args.save_masks:
                        masks_out[word] = (masks, scores)
            for key in hits:
                hits[key].sort(key=lambda h: -h[1])
            fout.write(json.dumps({"view": view, "vocab": vocab, "hits": hits}) + "\n")
            fout.flush()
            if args.save_masks:
                d = Path(args.save_masks)
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{view}.npz", **{f"{w}|{i}": np.packbits(m) for w, (ms, sc) in masks_out.items()
                                                         for i, m in enumerate(ms)},
                                    _scores=json.dumps({w: sc.tolist() for w, (ms, sc) in masks_out.items()}),
                                    _shape=np.array([img.height, img.width]))
            if j % 20 == 0 or j == len(todo):
                el = time.time() - t0
                print(f"[{j}/{len(todo)}] {el / j:.2f} s/view, ~{el / j * (len(todo) - j) / 3600:.1f} h left", flush=True)


if __name__ == "__main__":
    main()
