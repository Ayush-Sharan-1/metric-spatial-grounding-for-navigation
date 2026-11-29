"""Overlay viewer for waypoint labels: draws prompts and their labels on the rendered images.

    conda run -n msg-nav python scripts/view_labels.py --run data/runs/pilot_v2 [--n 6]

For a sample of instructions (n per answer type: point, no valid waypoint, not visible):
green dots = valid region (valid cells within the tolerance of the named spot); yellow =
tolerance circle; white cross = named spot; red dot = label; cyan = the label's clearance
circle. Writes ``<run>/inspect/labels_<k>.png``.
"""

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from msg_data.data_config import load_data_config
from msg_data.dataset import load_instructions, read_png
from msg_data.interiorgs.view_geometry import view_geometry
from msg_data.labels import LabelGeometry, Prompt


def circle_px(geo, centre, r, n=72):
    pts = []
    for t in np.linspace(0, 2 * math.pi, n):
        uv = geo.project(np.array([centre[0] + r * math.cos(t), centre[1] + r * math.sin(t)]))
        pts.append(uv)
    return pts


def draw_poly(d, pts, colour, width=2):
    seg = []
    for p in pts + [None]:
        if p is None:
            if len(seg) > 1:
                d.line(seg, fill=colour, width=width)
            seg = []
        else:
            seg.append(p)


def panel(run, rec, cfg, font):
    vg = view_geometry(run / rec["view"], cfg, cache_dir=run / "cache" / "geometry")
    geo = LabelGeometry.from_view_geometry(vg, max_unseen_frac=cfg.labels.max_unseen_frac,
                                         bottom_edge_free=cfg.labels.bottom_edge_free)
    pr = rec["prompt"]
    p = Prompt(pr["type"], pr["distance_m"], pr["side_cm"], pr["angle_deg"], pr["clearance_cm"])
    nominal = np.array(pr["nominal_xy"])
    tol = rec["label"]["tolerance_m"]
    img = Image.fromarray(read_png(run / rec["view"] / "rgb.png")).convert("RGB")
    d = ImageDraw.Draw(img)
    rr, cc, ctr, inside = geo._window(nominal, tol)
    ok = inside & geo.valid(p.clearance_m())[rr, cc]
    for q in ctr[ok][::3]:
        uv = geo.project(q)
        if uv:
            d.ellipse([uv[0] - 1.5, uv[1] - 1.5, uv[0] + 1.5, uv[1] + 1.5], fill=(0, 255, 0))
    draw_poly(d, circle_px(geo, nominal, tol), (255, 230, 0))
    uv = geo.project(nominal)
    if uv:
        x, y = uv
        d.line([(x - 7, y - 7), (x + 7, y + 7)], fill="white", width=3)
        d.line([(x - 7, y + 7), (x + 7, y - 7)], fill="white", width=3)
    if rec["answer"]["type"] == "point":
        lx = rec["label"]["xy"]
        if p.clearance_m() > 0:
            draw_poly(d, circle_px(geo, lx, p.clearance_m()), (0, 230, 255))
        u, v = rec["answer"]["px"]
        d.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(255, 0, 0), outline="black")
        ans = f"point (moved {100 * rec['label']['moved_m']:.0f} cm)"
    else:
        ans = f"{rec['answer']['reason']} ({rec['label'].get('why', '')})"
    mc = rec["label"].get("max_clearance_m")
    canvas = Image.new("RGB", (img.width, img.height + 44), "white")
    canvas.paste(img, (0, 44))
    dd = ImageDraw.Draw(canvas)
    dd.text((4, 2), rec["text"], fill="black", font=font)
    dd.text((4, 22), f"{rec['id']} | answer: {ans} | tolerance {100 * tol:.0f} cm"
            + (f" | best clearance near spot {100 * mc:.0f} cm" if mc is not None else ""), fill=(90, 90, 90), font=font)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--n", type=int, default=6, help="examples per answer type")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_data_config(args.config)
    run = Path(args.run)
    by = defaultdict(list)
    for r in load_instructions(run):
        by[r["answer"]["type"] if r["answer"]["type"] == "point" else r["answer"]["reason"]].append(r)
    rng = np.random.default_rng(args.seed)
    pick = []
    for k in ("point", "no_valid_waypoint", "not_visible"):
        rows = by.get(k, [])
        pick += [rows[i] for i in rng.choice(len(rows), min(args.n, len(rows)), replace=False)]
    font = ImageFont.load_default(size=15)
    panels = [panel(run, r, cfg, font) for r in pick]
    out = run / "inspect"
    out.mkdir(exist_ok=True)
    for j in range(0, len(panels), 6):
        group = panels[j:j + 6]
        w, h = group[0].size
        sheet = Image.new("RGB", (2 * w + 8, 3 * (h + 8)), "white")
        for i, p in enumerate(group):
            sheet.paste(p, ((i % 2) * (w + 8), (i // 2) * (h + 8)))
        sheet.save(out / f"labels_{j // 6 + 1}.png")
    print(f"{len(panels)} examples -> {out}/labels_*.png")


if __name__ == "__main__":
    main()
