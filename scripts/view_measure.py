"""Overlay sheets for measuring questions: draws what each answer measures on the image.

    conda run -n msg-nav python scripts/view_measure.py --run /mnt/e/.../runs/v0 [--file measure.jsonl] [--n 2]

Per question (n per kind): magenta dot = the marked point (orange = the second one); cyan = the
measured length (circle of the clearance; line from the robot's foot point; line straight
ahead; line between the two points). Writes ``<run>/inspect/measure_<k>.png``.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from msg_data.data_config import load_data_config
from msg_data.dataset import read_png
from msg_data.interiorgs.view_geometry import view_geometry
from msg_data.labels import LabelGeometry


def line(d, geo, a, b, colour, n=40, width=3):
    pts = [geo.project(a + (b - a) * t) for t in np.linspace(0, 1, n)]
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
    geo = LabelGeometry.from_view_geometry(vg)
    img = Image.fromarray(read_png(run / rec["view"] / "rgb.png")).convert("RGB")
    d = ImageDraw.Draw(img)
    kind, val = rec["measure"], rec["answer"]["value_m"]
    cyan = (0, 230, 255)
    if kind == "clearance":
        xy = np.array(rec["details"]["xy"])
        circ = [xy + val * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 73)]
        for a, b in zip(circ[:-1], circ[1:]):
            line(d, geo, a, b, cyan, n=2)
    elif kind == "distance":
        line(d, geo, np.zeros(2), np.array(rec["details"]["xy"]), cyan)
    elif kind == "free_ahead":
        line(d, geo, np.zeros(2), np.array([val, 0.0]), cyan)
    elif kind == "point_gap":
        line(d, geo, np.array(rec["details"]["xy"]), np.array(rec["details"]["xy2"]), cyan)
    if "anchor" in rec:
        for key, colour in (("px", (255, 0, 255)), ("px2", (255, 140, 0))):
            if key in rec["anchor"]:
                u, v = rec["anchor"][key]
                d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=colour, outline="black")
    c = Image.new("RGB", (img.width, img.height + 44), "white")
    c.paste(img, (0, 44))
    dc = ImageDraw.Draw(c)
    dc.text((4, 2), rec["text"].replace("<point2>", "[orange point]").replace("<point>", "[magenta point]"), fill="black", font=font)
    dc.text((4, 22), f"{rec['id']} | {kind} | answer {val:.2f} m", fill=(90, 90, 90), font=font)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--file", help="default <run>/measure.jsonl")
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--n", type=int, default=2, help="examples per kind")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    cfg = load_data_config(args.config)
    by = defaultdict(list)
    with open(args.file or run / "measure.jsonl") as f:
        for line_ in f:
            r = json.loads(line_)
            by[r["measure"]].append(r)
    rng = np.random.default_rng(args.seed)
    pick = []
    for k in ("clearance", "distance", "free_ahead", "point_gap"):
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
        sheet.save(out / f"measure_{j // 6 + 1}.png")
    print(f"{len(panels)} examples -> {out}/measure_*.png")


if __name__ == "__main__":
    main()
