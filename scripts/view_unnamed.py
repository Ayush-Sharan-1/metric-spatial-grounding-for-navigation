"""Contact sheet of obstacles SAM 3 left unnamed: the image with the obstacle point (and the disc
SAM 3's masks were checked in), a zoomed crop around it, every word SAM 3 was asked in that view,
the masks that did cover the point (word, score, covered share of the disc) and why no name was
given.

    conda run -n msg-nav python scripts/view_unnamed.py --run /mnt/e/.../runs/v0 [--n 12] [--seed 0]

Reads ``<run>/reasoning_named.jsonl`` and ``<run>/sam3_hits.jsonl``; writes
``<run>/inspect/unnamed_<k>.png`` (4 examples per sheet).
"""

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from msg_data.reasoning import where

RADIUS, MIN_COVER, MIN_SCORE = 10, 0.2, 0.5  # as used by sam3_detect.py / name_obstacles.py


def why_unnamed(hits) -> str:
    if not hits:
        return f"no mask covered {int(100 * MIN_COVER)}% of the {RADIUS} px circle"
    from name_obstacles import display_name  # noqa: E402  (same folder)
    usable = [h for h in hits if display_name(h[0]) is not None]
    if not usable:
        return "only unusable words covered it (" + ", ".join(h[0] for h in hits) + ")"
    return f"best usable mask scored {max(h[1] for h in usable):.2f}, below {MIN_SCORE}"


def panel(run, t, k, ref, hits, vocab, font, small):
    view = t["id"].rsplit("_p", 1)[0]
    img = Image.open(run / "views" / view / "rgb.png").convert("RGB")
    u, v = ref["px"]
    crop_r = 60
    box = (int(max(0, u - crop_r)), int(max(0, v - crop_r)), int(min(img.width, u + crop_r)), int(min(img.height, v + crop_r)))
    crop = img.crop(box).resize(((box[2] - box[0]) * 3, (box[3] - box[1]) * 3), Image.NEAREST)
    dcr = ImageDraw.Draw(crop)
    cu, cv = (u - box[0]) * 3, (v - box[1]) * 3
    dcr.ellipse([cu - RADIUS * 3, cv - RADIUS * 3, cu + RADIUS * 3, cv + RADIUS * 3], outline=(255, 40, 40), width=2)
    dcr.ellipse([cu - 4, cv - 4, cu + 4, cv + 4], fill=(255, 40, 40))
    d = ImageDraw.Draw(img)
    d.ellipse([u - RADIUS, v - RADIUS, u + RADIUS, v + RADIUS], outline=(255, 40, 40), width=2)
    d.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 40, 40))
    d.rectangle(box, outline=(255, 220, 0), width=2)
    lines = [f"{t['id']}  obstacle {k}: {where(ref['xy'])}  (InteriorGS box here: {ref.get('igs_name') or 'none'})",
             "Why unnamed: " + why_unnamed(hits),
             "Masks covering the point: " + ("; ".join(f"{h[0]} {h[1]:.2f} ({int(100 * h[2])}% of circle)" for h in hits) if hits else "none")]
    words = f"Words tried ({len(vocab)}): " + ", ".join(vocab)
    body = []
    for line in lines:
        body += textwrap.wrap(line, 120)
    small_lines = textwrap.wrap(words, 150)
    w = img.width + 8 + crop.width
    h = max(img.height, crop.height) + 8 + 17 * len(body) + 14 * len(small_lines) + 8
    c = Image.new("RGB", (w, h), "white")
    c.paste(img, (0, 0))
    c.paste(crop, (img.width + 8, 0))
    dc = ImageDraw.Draw(c)
    y = max(img.height, crop.height) + 6
    for line in body:
        dc.text((4, y), line, fill="black", font=font)
        y += 17
    for line in small_lines:
        dc.text((4, y), line, fill=(90, 90, 90), font=small)
        y += 14
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    hits, vocab = {}, {}
    with open(run / "sam3_hits.jsonl") as f:
        for line in f:
            r = json.loads(line)
            hits.update(r["hits"])
            vocab[r["view"]] = r["vocab"]
    cands = []
    with open(run / "reasoning_named.jsonl") as f:
        for line in f:
            t = json.loads(line)
            for k, ref in enumerate(t["refs"]):
                key = f"{t['id']}/{k}"
                if ref.get("px") is not None and not ref.get("name") and key in hits:
                    cands.append((t, k, ref, hits[key]))
    rng = np.random.default_rng(args.seed)
    seen_views, pick = set(), []
    for i in rng.permutation(len(cands)):  # one example per view
        t = cands[i][0]
        view = t["id"].rsplit("_p", 1)[0]
        if view not in seen_views:
            seen_views.add(view)
            pick.append(cands[i])
        if len(pick) == args.n:
            break
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    font = ImageFont.load_default(size=14)
    small = ImageFont.load_default(size=11)
    panels = [panel(run, t, k, ref, h, vocab[t["id"].rsplit("_p", 1)[0]], font, small) for t, k, ref, h in pick]
    out = run / "inspect"
    out.mkdir(exist_ok=True)
    for j in range(0, len(panels), 4):
        group = panels[j:j + 4]
        w = max(p.width for p in group)
        sheet = Image.new("RGB", (w, sum(p.height + 10 for p in group)), "white")
        y = 0
        for p in group:
            sheet.paste(p, (0, y))
            y += p.height + 10
        sheet.save(out / f"unnamed_{j // 4 + 1}.png")
    n_none = sum(1 for c in cands if not c[3])
    print(f"{len(cands)} unnamed obstacles with SAM 3 results; no mask near the point: {n_none} "
          f"({100 * n_none / max(len(cands), 1):.0f}%); {len(panels)} examples -> {out}/unnamed_*.png")


if __name__ == "__main__":
    main()
