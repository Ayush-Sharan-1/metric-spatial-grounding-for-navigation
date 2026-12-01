"""Review sheets for the Phase 4 reasoning traces: the image with the target, the answer and each
obstacle point (and SAM 3's mask for its name, if masks were saved), plus the reasoning text.

    conda run -n msg-nav python scripts/view_reasoning.py --run /mnt/e/.../runs/v0 \\
        [--traces <run>/reasoning_named.jsonl] [--masks DIR] [--n 12] [--seed 0] [--flagged] [--out-name reasoning]

Colours: magenta cross = the target the instruction names; green dot = the answer point; obstacle
points: cyan = named (SAM 3 and InteriorGS agree or InteriorGS has no box there), orange =
named but flagged (InteriorGS disagrees), red = unnamed; the named mask is outlined in the same
colour. Writes ``<run>/inspect/<out-name>_<k>.png`` (6 panels per sheet).
"""

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from msg_data.reasoning import render_trace

CYAN, ORANGE, RED, GREEN, MAGENTA = (0, 220, 255), (255, 150, 0), (255, 40, 40), (40, 230, 60), (255, 0, 255)


def text_for_sheet(trace) -> str:
    return render_trace(trace, lambda px, label: "[•]")


def mask_for(masks_npz, word, px, radius=10):
    """The saved mask of ``word`` covering most of the disc around ``px``."""
    if masks_npz is None or word is None:
        return None
    h, w = masks_npz["_shape"]
    yy, xx = np.ogrid[:h, :w]
    disc = (yy - px[1]) ** 2 + (xx - px[0]) ** 2 <= radius ** 2
    best, best_frac = None, 0.0
    for key in masks_npz.files:
        if not key.startswith(word + "|"):
            continue
        m = np.unpackbits(masks_npz[key])[: h * w].reshape(h, w).astype(bool)
        f = m[disc].mean()
        if f > best_frac:
            best, best_frac = m, f
    return best


def outline(mask):
    e = mask.copy()
    e[1:-1, 1:-1] = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    return mask & ~e


def panel(run, t, rec, masks_dir, font):
    view = t["id"].rsplit("_p", 1)[0]
    img = Image.open(run / "views" / view / "rgb.png").convert("RGB")
    arr = np.asarray(img).copy()
    npz = None
    if masks_dir and (Path(masks_dir) / f"{view}.npz").exists():
        npz = np.load(Path(masks_dir) / f"{view}.npz")
    for r in t["refs"]:
        if r.get("px") is None or not r.get("name"):
            continue
        m = mask_for(npz, r["name"], r["px"])
        if m is not None:
            arr[outline(m)] = ORANGE if r.get("name_flag") else CYAN
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    from msg_data.labels import Prompt
    p = Prompt(**{k: v for k, v in rec["prompt"].items() if k in ("type", "distance_m", "side_cm", "angle_deg", "clearance_cm")})
    if rec["answer"]["type"] == "point":
        u, v = rec["answer"]["px"]
        d.ellipse([u - 7, v - 7, u + 7, v + 7], fill=GREEN, outline="black")
    for k, r in enumerate(t["refs"]):
        if r.get("px") is None:
            continue
        col = (ORANGE if r.get("name_flag") else CYAN) if r.get("name") else RED
        u, v = r["px"]
        d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=col, outline="black")
        label = r.get("name") or "?"
        if r.get("name_flag"):
            label += f" (IGS: {r.get('igs_name')})"
        d.text((u + 8, v - 8), label, fill=col, font=font, stroke_width=2, stroke_fill="black")
    lines = []
    for para in text_for_sheet(t).split("\n") + [f"Answer: {rec['answer'].get('reason') or 'point'}"]:
        lines += textwrap.wrap(para, 88) or [""]
    head = 22
    c = Image.new("RGB", (img.width, img.height + head + 17 * len(lines) + 6), "white")
    c.paste(img, (0, head))
    dc = ImageDraw.Draw(c)
    dc.text((4, 3), f"{t['id']} | {t['case']} | {rec['text'][:70]}", fill=(60, 60, 60), font=font)
    for i, line in enumerate(lines):
        dc.text((4, img.height + head + 3 + 17 * i), line, fill="black", font=font)
    _ = p
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--traces", help="default <run>/reasoning_named.jsonl")
    ap.add_argument("--masks", help="dir of saved SAM 3 masks (scripts/sam3_detect.py --save-masks)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flagged", action="store_true", help="only traces with a flagged name")
    ap.add_argument("--out-name", default="reasoning")
    args = ap.parse_args()
    run = Path(args.run)
    traces = [json.loads(line) for line in open(args.traces or run / "reasoning_named.jsonl")]
    traces = [t for t in traces if t["refs"] and (not args.flagged or any(r.get("name_flag") for r in t["refs"]))]
    rng = np.random.default_rng(args.seed)
    pick = [traces[i] for i in rng.choice(len(traces), min(args.n, len(traces)), replace=False)]
    want = {t["id"] for t in pick}
    recs = {}
    with open(run / "instructions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want:
                recs[r["id"]] = r
    font = ImageFont.load_default(size=14)
    panels = [panel(run, t, recs[t["id"]], args.masks, font) for t in pick]
    out = run / "inspect"
    out.mkdir(exist_ok=True)
    for j in range(0, len(panels), 6):
        group = panels[j:j + 6]
        w = max(p.width for p in group)
        h = max(p.height for p in group)
        sheet = Image.new("RGB", (2 * w + 8, 3 * (h + 8)), "white")
        for i, p in enumerate(group):
            sheet.paste(p, ((i % 2) * (w + 8), (i // 2) * (h + 8)))
        sheet.save(out / f"{args.out_name}_{j // 6 + 1}.png")
    print(f"{len(panels)} examples -> {out}/{args.out_name}_*.png")


if __name__ == "__main__":
    main()
